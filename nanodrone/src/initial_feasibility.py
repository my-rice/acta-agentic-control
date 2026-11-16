from __future__ import annotations
import numpy as np


def initial_violation_masks(states, system):

    states=np.asarray(states)
    pos=states.reshape(len(states),int(system['n_agents']),-1)[...,system['position_indices']]
    radius=float(system.get('agent_radius',0))

    flags={name:np.zeros(len(states),dtype=bool) for name in ['boundary','inter_drone','floating_obstacle','pillar']}
    if system.get('bounds') is not None:
        b=np.asarray(system['bounds'])
        flags['boundary']=np.any((pos<b[::2]+radius)|(pos>b[1::2]-radius),axis=(1,2))

    for i in range(int(system['n_agents'])):
        for j in range(i+1,int(system['n_agents'])):
            flags['inter_drone'] |= np.linalg.norm(pos[:,i]-pos[:,j],axis=-1)<float(system['min_dist'])
 
    for obstacle in system.get('obstacles',[]):
        normalized=(pos-np.asarray(obstacle['center']))/np.asarray(obstacle['radii'])
        flags['floating_obstacle'] |= np.any(np.sum(normalized**2,axis=-1)<1,axis=1)
   
    for box in system.get('box_obstacles',[]):
        extent=np.asarray(box['half_extents'])+radius+float(box.get('clearance',0))
        flags['pillar'] |= np.any(np.all(np.abs(pos-np.asarray(box['center']))<extent,axis=-1),axis=1)
   
    flags['nonfinite']=~np.isfinite(states).all(axis=1)
    flags['any']=np.logical_or.reduce(list(flags.values()))
    return flags


def resample_infeasible_positions(states, *, key, x0, std_ini, init_noise_mask, system, max_attempts=1000):
    """Reject invalid positions before rollout; preserve all other initial components.

    Each replacement draws all vehicles' position offsets from the same Gaussian.
    Deterministic retry keys give identical inputs to all frozen controllers.
    """
   
    import jax.numpy as jnp
    import jax.random as jr
    samples=np.asarray(states).copy()
    initial=samples.copy()
    pos_idx=np.array([agent*(samples.shape[1]//int(system['n_agents']))+axis
   
                      for agent in range(int(system['n_agents'])) for axis in system['position_indices']])
    invalid=initial_violation_masks(samples,system)['any']
    attempts=np.zeros(len(samples),dtype=int)
    original_indices=np.flatnonzero(invalid).tolist()
  
    for retry in range(1,max_attempts+1):
        
        if not invalid.any(): break
        noise=jr.normal(jr.fold_in(key,retry),samples.shape,dtype=states.dtype)
        candidate=np.asarray(x0[None,:]+std_ini*noise*init_noise_mask[None,:])
        rows=np.flatnonzero(invalid)
        samples[np.ix_(rows,pos_idx)]=candidate[np.ix_(rows,pos_idx)]
        attempts[rows]+=1
        invalid=initial_violation_masks(samples,system)['any']
   
    if invalid.any():
        raise RuntimeError(f'Could not sample feasible initial positions after {max_attempts} attempts')
   
    non_position=np.setdiff1d(np.arange(samples.shape[1]),pos_idx)
    np.testing.assert_array_equal(samples[:,non_position],initial[:,non_position])
    return jnp.asarray(samples),{
        'enabled':True,'method':'rejection of all-vehicle position offsets before simulation',
        'original_infeasible_count':len(original_indices),'original_infeasible_indices':original_indices,
        'position_redraws':int(attempts.sum()),'attempts_by_episode':attempts.tolist(),
        'final_infeasible_count':0,'episodes_dropped':0,
        'attitude_and_initial_velocities_preserved':True,
    }
