"""Encoder/IMU forward velocity estimate with wheel rolling constraints.

Only the 57 SDK observations are used. Lifted feet receive exponentially lower
weight according to their reconstructed height above the lowest wheel bottom.
"""
import numpy as np
DEFAULT=np.array([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65])
SIDE=np.array([1.,-1.,1.,-1.]);FORE=np.array([1.,1.,-1.,-1.])
def forward_velocity_numpy(obs):
    q=(obs[9:21]+DEFAULT).reshape(4,3);dq=(obs[25:37]*20.).reshape(4,3)
    hip,hy,knee=q.T
    px=.18*(np.sin(hy)+np.sin(hy+knee));pz=-.18*(np.cos(hy)+np.cos(hy+knee))
    x=px+FORE*.2277;y=SIDE*.123791*np.cos(hip)+pz*np.sin(hip)+SIDE*.0574
    z=-SIDE*.123791*np.sin(hip)+pz*np.cos(hip)
    dx=.18*(np.cos(hy)+np.cos(hy+knee))*dq[:,1]+.18*np.cos(hy+knee)*dq[:,2]
    gyro=obs[:3]*4.;gravity=obs[3:6]/max(.5,np.linalg.norm(obs[3:6]))
    axle_up=gravity[1]*np.cos(hip)-gravity[2]*np.sin(hip)
    radius=.081*np.sqrt(np.maximum(.01,1.-axle_up**2))+.0185*np.abs(axle_up)
    bottom=-(gravity[0]*x+gravity[1]*y+gravity[2]*z)-radius
    weights=np.exp(-np.clip(bottom-bottom.min(),0.,.05)/.002)
    # Wheel spin relative to the ground includes hip-y/knee angular velocity.
    # Account for base rotation and the cylinder's actual lowest contact point.
    ag=-axle_up;den=np.sqrt(np.maximum(.01,1.-ag**2))
    lever_y=.081*(gravity[1]+ag*np.cos(hip))/den-.0185*np.sign(ag)*np.cos(hip)
    lever_z=.081*(gravity[2]-ag*np.sin(hip))/den+.0185*np.sign(ag)*np.sin(hip)
    spin=obs[37:41]*20.+dq[:,1]+dq[:,2]
    omega_y=gyro[1]-spin*np.cos(hip);omega_z=gyro[2]+spin*np.sin(hip)
    velocity=-dx-gyro[1]*z+gyro[2]*y-omega_y*lever_z+omega_z*lever_y
    return float(np.clip(np.sum(weights*velocity)/max(.01,weights.sum()),-.3,.3))

def forward_velocity_torch(obs,default,side,fore):
    import torch
    q=(obs[:,9:21]+default[:12]).reshape(-1,4,3);dq=(obs[:,25:37]*20.).reshape(-1,4,3)
    hip,hy,knee=q[:,:,0],q[:,:,1],q[:,:,2]
    px=.18*(torch.sin(hy)+torch.sin(hy+knee));pz=-.18*(torch.cos(hy)+torch.cos(hy+knee))
    x=px+fore*.2277;y=side*.123791*torch.cos(hip)+pz*torch.sin(hip)+side*.0574
    z=-side*.123791*torch.sin(hip)+pz*torch.cos(hip)
    dx=.18*(torch.cos(hy)+torch.cos(hy+knee))*dq[:,:,1]+.18*torch.cos(hy+knee)*dq[:,:,2]
    gyro=obs[:,:3]*4.;gravity=obs[:,3:6]/torch.clamp(torch.linalg.vector_norm(obs[:,3:6],dim=-1,keepdim=True),min=.5)
    axle_up=gravity[:,1:2]*torch.cos(hip)-gravity[:,2:3]*torch.sin(hip)
    radius=.081*torch.sqrt(torch.clamp(1.-axle_up.square(),min=.01))+.0185*axle_up.abs()
    bottom=-(gravity[:,0:1]*x+gravity[:,1:2]*y+gravity[:,2:3]*z)-radius
    weights=torch.exp(-torch.clamp(bottom-bottom.amin(-1,keepdim=True),0.,.05)/.002)
    ag=-axle_up;den=torch.sqrt(torch.clamp(1.-ag.square(),min=.01))
    lever_y=.081*(gravity[:,1:2]+ag*torch.cos(hip))/den-.0185*torch.sign(ag)*torch.cos(hip)
    lever_z=.081*(gravity[:,2:3]-ag*torch.sin(hip))/den+.0185*torch.sign(ag)*torch.sin(hip)
    spin=obs[:,37:41]*20.+dq[:,:,1]+dq[:,:,2]
    omega_y=gyro[:,1:2]-spin*torch.cos(hip);omega_z=gyro[:,2:3]+spin*torch.sin(hip)
    velocity=-dx-gyro[:,1:2]*z+gyro[:,2:3]*y-omega_y*lever_z+omega_z*lever_y
    return torch.clamp((weights*velocity).sum(-1,keepdim=True)/torch.clamp(weights.sum(-1,keepdim=True),min=.01),-.3,.3)
