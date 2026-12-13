"""根据当前监督损失的残差，选择原网络中固定数量的局部网格特征。"""
import torch

from modela_constrained_readout import violation_penalty
from modela_mesh_features import _capture, fit_mesh_data
from modela_native_mlp_update import correct_last_mlp
from modela_spatial_update import _centers


@torch.no_grad()
def _choose_features(latent, previous_units, std, error, points, size, norm, *, retain_from=None, adaptive_centers=False):
    dynamic_start = size if retain_from is None else retain_from
    dynamic=torch.cat((previous_units[:,dynamic_start:],torch.ones_like(previous_units[:,:1])),1)/std
    left,s,_=torch.linalg.svd(dynamic,full_matrices=False,driver="gesvd")
    left=left[:,s>s[0]*max(dynamic.shape)*torch.finfo(s.dtype).eps]
    residual=error-left@(left.T@error)
    priority = residual.norm(dim=1) if adaptive_centers else None
    centers,width=_centers(points,min(2*size,len(points)-1),priority)
    centers=centers.repeat(3,1)
    radius=torch.cat((.65*width,1.3*width,2.6*width)).square()
    directions=points.new_zeros((len(radius),11))
    directions[:,1]=1.-centers.square().sum(1)/radius
    directions[:,2:5]=2*centers/radius[:,None]
    directions[:,5]=-1./radius
    directions[:,0]=-directions.sum(1)
    std_in=(latent.var(1,unbiased=False,keepdim=True)+norm.eps).sqrt()
    gain=2.*std_in.median()/.1
    dictionary=points.new_empty((len(points),len(directions)),dtype=torch.float64)
    for start in range(0,len(directions),384):
        selected=slice(start,start+384)
        features=torch.nn.functional.gelu((latent[:,:11]@directions[selected].T)*gain/std_in)/std
        features=features-left@(left.T@features)
        dictionary[:,selected]=features/features.norm(dim=0).clamp_min(1e-12)
    correlations=dictionary.T@residual
    gram=dictionary.T@dictionary
    del dictionary
    diagonal=gram.diag().clone()
    factors=gram.new_zeros((len(radius),size))
    picks=[]
    for column in range(size):
        score=correlations.square().sum(1)/diagonal.clamp_min(1e-12)
        score[diagonal<max(dynamic.shape)*torch.finfo(diagonal.dtype).eps]=-1.
        index=score.argmax()
        if score[index].item()<0.:
            return None
        picks.append(index)
        past=factors[:,:column]
        update=gram[:,index] if not column else gram[:,index]-past@past[index,:]
        denom=diagonal[index].sqrt()
        update=update/denom
        weight=correlations[index].clone()/denom
        factors[:,column]=update
        correlations-=update[:,None]*weight
        diagonal-=update.square()
        diagonal[index]=-1.
    return gain*directions[torch.stack(picks)]/norm.weight[:11].double()


@torch.no_grad()
def adapt_mesh_centers(model,optimizer,make_records,physics,interface,scale,gate,controls):
    original_rows=make_records()
    if len(original_rows)!=1 or not original_rows[0].joint:
        return None
    row=original_rows[0]
    block=model.blocks[-1]
    first,last=block.ln_mlp1[1].layers[0],block.ln_mlp1[1].layers[-1]
    norm_in,norm_out,head=block.ln_mlp1[0],block.ln_mlp2[0],block.ln_mlp2[-1]
    modules=first,last,head
    weights=[(m.weight.clone(),m.bias.clone()) for m in modules]
    moments={p:optimizer.state[p] for m in modules for p in m.parameters() if p in optimizer.state}
    def restore():
        for m,(w,b) in zip(modules,weights,strict=True):
            m.weight.copy_(w)
            m.bias.copy_(b)
            for p in m.parameters():
                if p in moments:
                    optimizer.state[p]=moments[p]
    def objective(r):
        mse=((r.field-r.target)/scale).square().mean((0,1))
        term=physics(r.field,r.context)
        j=interface.window_loss(r.index,r.field,r.context.previous)
        return ((mse.mean()+term.loss+term.boundary_loss+interface.coefficient*j).item(),
                j.item(),violation_penalty(mse,term,physics,gate).item())
    baseline,j_before,_=objective(row)
    xyz=row.context.embedding[0]
    low,high=xyz.amin(0),xyz.amax(0)
    radius=(high-low)/2
    points=((xyz-(high+low)/2)/radius.masked_fill(radius==0,1)).double()
    predict=lambda:(None,make_records()[0].field)
    committed=False
    try:
        for size in (first.out_features//2, 3*first.out_features//4):
            restore()
            last.weight[:,:size].zero_()
            last.weight[:11].zero_()
            last.bias[:11].zero_()
            _,(latent,hidden,output)=_capture(predict,(norm_in,last,norm_out))
            std=(output.var(1,unbiased=False,keepdim=True)+norm_out.eps).sqrt()
            typical=std.median()
            head.weight.zero_()
            for channel in range(4):
                head.weight[channel,6+channel]=typical/(.1*norm_out.weight[6+channel])
                head.weight[channel,0]=-typical/(.1*norm_out.weight[0])
            head.bias.copy_(-(head.weight@norm_out.bias.double()))
            field=predict()[1]
            error=((row.target.double()-field.double())/scale.double())[0]
            selected=_choose_features(latent,hidden,std,error,points,size,norm_in)
            if selected is None:
                continue
            first.weight[:size].zero_()
            first.weight[:size,:11].copy_(selected)
            first.bias[:size].copy_(-(selected@norm_in.bias[:11].double()))
            fit_mesh_data(model,predict,row.target,scale,torch.ones_like(scale)/len(scale),gate.data_rmse,full=True)
            result=correct_last_mlp(model,optimizer,make_records,physics,interface,scale,gate,controls)
            if result is None:
                continue
            value,j,excess=objective(make_records()[0])
            if excess!=0. or value>=baseline or j>j_before:
                continue
            for m in modules:
                optimizer.state.pop(m.weight,None)
                optimizer.state.pop(m.bias,None)
            from modela_mesh_features import preserve_mesh_coordinates
            preserve_mesh_coordinates(model,optimizer,model.modela_mesh_input_neurons,size)
            result.update(spatial_units=size,merit=value)
            committed=True
            return result
        return None
    finally:
        if not committed:
            restore()
