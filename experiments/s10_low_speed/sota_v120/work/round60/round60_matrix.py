"""Fixed-condition matrix built from the official S10 terrain functions.

Exactly three difficulties (0, .5, 1), five terrain families, five commands,
two payloads/COM positions and two friction settings. Starts touch real terrain.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import onnx
from s10_phase_clock import PhaseClockTorch
from s10_heat_integral import PhysicsTorqueIntegral
from s10_policy import load_baseline

FUNCTIONS={}
GENERATED=[]
TERRAINS=['pyramid_stairs','boxes','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv']
COLS=[0,1,2,6,8]
COMMANDS=[[.05,0.,0.],[0.,.05,0.],[0.,0.,.05],[.5,0.,0.],[0.,.3,0.]]


def quantized_terrain(difficulty,cfg):
    value=[0.,.5,1.][min(2,int(difficulty*3.))]
    GENERATED.append({'configuration':type(cfg).__name__,'difficulty':value})
    return FUNCTIONS[type(cfg)](value,cfg)


def configure_matrix(cfg):
    assert cfg.scene.num_envs==300,'Matrix is 5 terrains x 3 difficulties x 5 commands x 2 loads x 2 frictions'
    gen=cfg.scene.terrain.terrain_generator
    gen.num_rows=3;gen.num_cols=10;gen.curriculum=True;gen.difficulty_range=(0.,1.)
    gen.use_cache=False
    for name,sub in gen.sub_terrains.items():
        if sub.proportion>0.:
            FUNCTIONS[type(sub)]=sub.function
            sub.function=quantized_terrain
    cfg.scene.terrain.max_init_terrain_level=0
    return cfg


def evaluate_matrix(env,a,opts):
    n=env.num_envs;device=env.device;robot=env.scene['robot'];out=Path(a.output)
    labels=[];rows=[];cols=[];targets=[];loads=[];mu=[]
    for ti,name in enumerate(TERRAINS):
        for level in range(3):
            for ci,cmd in enumerate(COMMANDS):
                for payload in [0.,3.]:
                    for friction in [.7,1.1]:
                        labels.append({'terrain':name,'difficulty':[0.,.5,1.][level],
                            'command':cmd,'payload_kg':payload,'friction':friction,'level':level})
                        rows.append(level);cols.append(COLS[ti]);targets.append(cmd);loads.append(payload);mu.append(friction)
    levels=torch.tensor(rows,device=device);types=torch.tensor(cols,device=device)
    terrain=env.scene.terrain
    origins=terrain.terrain_origins[levels,types].clone()
    # Record the actual generated collision mesh, rather than a schematic course.
    from isaaclab.utils.warp import raycast_mesh
    coordinates=torch.linspace(-3.9,3.9,157,device=device)
    xx,yy=torch.meshgrid(coordinates,coordinates,indexing='ij')
    tiles=torch.stack([terrain.terrain_origins[level,column] for column in COLS for level in range(3)])
    starts=tiles[:,None,:]+torch.stack([xx.flatten(),yy.flatten(),torch.full_like(xx.flatten(),20.)],-1)[None,:,:]
    directions=torch.zeros_like(starts);directions[:,:,2]=-1.
    sensor=env.scene['height_scanner_base'];mesh=sensor.meshes[env.cfg.scene.height_scanner_base.mesh_prim_paths[0]]
    hits=raycast_mesh(starts,directions,mesh)[0]
    assert torch.isfinite(hits).all(),'Heightmap ray missed official terrain'
    np.savez_compressed(out/'terrain_heightmaps.npz',coordinate=coordinates.cpu().numpy(),
        height=(hits[:,:,2]-tiles[:,None,2]).reshape(15,157,157).cpu().numpy(),
        tile_origin=tiles.cpu().numpy(),terrains=np.array(TERRAINS),difficulties=np.array([0.,.5,1.]))
    terrain.env_origins[:]=origins
    terrain.terrain_levels[:]=levels;terrain.terrain_types[:]=types
    cmd=torch.tensor(targets,device=device)
    axes=cmd.abs().argmax(-1)
    horizontal=torch.where(axes==2,1,axes)
    index=torch.arange(n,device=device)
    # Physical conditions are set once, then retained across policy rollouts.
    ids=torch.arange(n,device='cpu')
    base_id=robot.find_bodies('base_link')[0][0]
    masses=robot.root_physx_view.get_masses().clone()
    masses[:,base_id]+=torch.tensor(loads,device=masses.device)
    robot.root_physx_view.set_masses(masses,ids)
    coms=robot.root_physx_view.get_coms().clone()
    coms[:,base_id,1]+=torch.tensor(loads,device=coms.device).gt(0.)*.02
    robot.root_physx_view.set_coms(coms,ids)
    material=robot.root_physx_view.get_material_properties().clone()
    material[:,:,:2]=torch.tensor(mu,device=material.device)[:,None,None]
    robot.root_physx_view.set_material_properties(material,ids)
    original=load_baseline(a.baseline,device)
    root=Path(a.phase_parameters).parents[2]
    v59=torch.jit.load(str(root/'artifacts/phase_v59_full/policy_jit.pt'),map_location=device).eval()
    chosen=torch.jit.load(opts.teacher,map_location=device).eval()
    chosen_metadata={p.key:p.value for p in onnx.load(str(Path(opts.teacher).with_name('policy.onnx'))).metadata_props}
    velocity_history_frames=int(chosen_metadata.get('velocity_history_frames','0'))
    policies=[('original',original),('v59',v59)]
    if opts.matrix_reference_repeat:policies=[('original',original),('original_repeat',original)]
    if opts.policy_kind in ['residual','native','phase_native']:policies.append(('candidate',chosen))
    reference=json.loads(Path(opts.matrix_reference).read_text()) if opts.matrix_reference else None
    if opts.matrix_candidate_only:
        assert reference is not None,'Candidate-only matrix requires saved original physical hashes'
        policies=[('candidate',chosen)]
    term=env.command_manager.get_term('base_velocity')
    heat=PhysicsTorqueIntegral(env)
    phase=json.loads(Path(a.phase_parameters).read_text())['parameters'][3]
    (out/'conditions.json').write_text(json.dumps({'cases':labels,'generated_terrain':GENERATED,
        'matrix_definition':'First band crossing >=0.93 m, route complete >=1.2 m; yaw >=1 rad with drift <=0.5 m. Failure sticky before route complete.',
        'sampling':'Moving interval beginning at t=3 s; early completion is followed by stop and excluded from moving metrics.'},indent=2))
    comparisons={}
    for tag,actor in policies:
        native_history=None
        velocity_history=None
        if tag=='candidate' and velocity_history_frames:
            from factory_history_policy import HistoryBuffer
            velocity_history=HistoryBuffer(velocity_history_frames,1)
        if tag=='candidate' and opts.policy_kind=='native':
            from factory_history_policy import history_for_model
            native_history=history_for_model(opts.teacher)
        torch.manual_seed(a.seed+817);np.random.seed(a.seed+817)
        heat.enabled=False;heat.sum_squared.zero_();heat.sum_power.zero_();heat.peak.zero_();heat.count.zero_()
        env.reset()
        terrain.env_origins[:]=origins
        state=robot.data.default_root_state.clone();state[:,:3]+=origins
        edges=torch.tensor([1.5 if r['terrain']=='pyramid_stairs' else 1. for r in labels],device=device)
        state[index,horizontal]+=-edges-.45
        state[:,3:7]=torch.tensor([1.,0.,0.,0.],device=device);state[:,7:]=0.
        robot.write_root_state_to_sim(state)
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),torch.zeros_like(robot.data.joint_vel))
        env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.step_dt)
        ground=env.scene['height_scanner_base'].data.ray_hits_w[:,:,2].median(-1).values
        assert torch.isfinite(ground).all()
        state[:,2]=ground+.45;robot.write_root_state_to_sim(state)
        env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.step_dt)
        start=state[:,:3].clone()
        snapshots={'root':state.cpu().numpy(),'joint_position':robot.data.joint_pos.cpu().numpy(),
            'masses':robot.root_physx_view.get_masses().cpu().numpy(),
            'coms':robot.root_physx_view.get_coms().cpu().numpy(),
            'inertias':robot.root_physx_view.get_inertias().cpu().numpy(),
            'materials':robot.root_physx_view.get_material_properties().cpu().numpy()}
        hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in snapshots.items()}
        np.savez_compressed(out/f'{tag}_initial.npz',**snapshots)
        if comparisons:
            assert hashes==comparisons['original']['initial_hashes'], 'Unequal initial physical conditions'
        if reference:
            assert hashes==reference['original']['initial_hashes'],'Saved reference physical conditions differ'
        settings={'trigger_tilt':.18,'settle_tilt':.06,'settle_gyro':.4,'settle_s':.3}
        if tag=='candidate' and opts.clock_recovery=='terrain':settings.update(trigger_tilt=.3,settle_tilt=.22)
        if tag=='candidate' and opts.clock_recovery=='cautious':settings.update(trigger_tilt=.12,settle_tilt=.06)
        if tag=='candidate' and opts.clock_recovery=='filtered':settings.update(trigger_tilt=.3,settle_tilt=.22,tilt_filter_tau_s=.5,filtered_trigger_tilt=.1,filtered_settle_tilt=.06)
        if tag=='candidate':
            for key in ['trigger_tilt','settle_tilt','yaw_trigger_tilt','yaw_settle_tilt','raw_blend_margin','soft_blend_start','soft_blend_stop']:
                if 'recovery_'+key in chosen_metadata:settings[key]=float(chosen_metadata['recovery_'+key])
        yaw_period=float(json.loads(Path(a.yaw_parameters).read_text())['parameters'][3]) if a.yaw_parameters else phase
        policy_period=float(chosen_metadata.get('phase_period_s',phase)) if tag=='candidate' else phase
        if tag=='candidate':yaw_period=float(chosen_metadata.get('yaw_phase_period_s',yaw_period))
        clock=PhaseClockTorch(n,device,policy_period,yaw_enabled=True,yaw_period=yaw_period,recovery=settings,preserve_heading_on_recovery=True,
            reset_on_mode_change=(tag=='candidate' and chosen_metadata.get('reset_on_phase_mode_change')=='1'))
        joint_ids=robot.find_joints(env.cfg.joint_names,preserve_order=True)[0]
        failed=torch.zeros(n,device=device,dtype=torch.bool);finished=failed.clone();crossed=failed.clone()
        approached=failed.clone();ended=failed.clone();rotation=torch.zeros(n,device=device)
        last_yaw=torch.zeros(n,device=device);first_time=torch.full((n,),-1.,device=device)
        sums=torch.zeros(n,3,device=device);squares=torch.zeros_like(sums);count=torch.zeros(n,device=device)
        reverse=torch.zeros_like(count);recover=torch.zeros_like(count)
        physics_sum=torch.zeros_like(heat.sum_squared);physics_count=torch.zeros(n,device=device)
        previous_heat=heat.sum_squared.clone();max_advance=torch.zeros(n,device=device)
        trajectories=[];alive=[];probes=[];probe_times=[];probe_failures=[];probe_contacts=[]
        contact_sensor=env.scene['contact_forces']
        for step in range(round(a.duration/env.step_dt)):
            time=step*env.step_dt
            moving=(time>=3.)&~ended
            term.vel_command_b[:]=torch.where(moving[:,None],cmd,0.)
            term.is_standing_env[:]=False;term.is_heading_env[:]=False;term.time_left[:]=1.e6
            obs=env.observation_manager.compute()['policy']
            q=robot.data.root_quat_w
            yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
            clock_state=clock.update(obs,yaw,time)
            full=torch.cat([obs,clock_state,robot.data.applied_torque[:,joint_ids]/50.],-1)
            if velocity_history is not None:
                full=torch.cat([velocity_history.update(obs),clock_state,robot.data.applied_torque[:,joint_ids]/50.],-1)
            contact_snapshot=contact_sensor.data.net_forces_w.clone() if time<=12. and step%5==0 else None
            native_obs=native_history.update(obs) if native_history is not None else obs
            with torch.inference_mode():action=actor(native_obs if tag.startswith('original') or (tag=='candidate' and opts.policy_kind=='native') else full)
            heat.enabled=time>=3.
            _,_,terminated,truncated,_=env.step(action)
            if time<=12. and step%5==0:
                probes.append(torch.cat([full,action],-1).clone());probe_times.append(time)
                probe_failures.append((failed|terminated|truncated).clone())
                probe_contacts.append(contact_snapshot)
            delta_heat=heat.sum_squared-previous_heat;previous_heat.copy_(heat.sum_squared)
            physics_sum+=delta_heat*moving[:,None];physics_count+=moving*env.cfg.decimation
            failed|=(terminated|truncated)&~ended
            displacement=robot.data.root_pos_w-start
            advance=displacement[index,horizontal]
            max_advance=torch.maximum(max_advance,torch.where(~failed&~ended,advance,0.))
            rotation+=torch.atan2(torch.sin(yaw-last_yaw),torch.cos(yaw-last_yaw));last_yaw=yaw.clone()
            sideways=displacement[index,1-horizontal].abs()
            route_ok=sideways<.5
            yaw_ok=torch.linalg.vector_norm(displacement[:,:2],dim=-1)<.5
            progress=torch.where(axes==2,rotation,advance)
            approached|=(progress>=.17)&~failed
            pass_now=torch.where(axes==2,(rotation>=1.)&yaw_ok,(advance>=.93)&route_ok)&~failed
            crossed|=pass_now
            complete=torch.where(axes==2,(rotation>=1.2)&yaw_ok,(advance>=1.2)&route_ok)&~failed
            first_time=torch.where(complete&~finished,time,first_time)
            finished|=complete
            ended|=finished|failed
            if time>=3.:
                velocity=torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1)
                sums+=velocity*moving[:,None];squares+=velocity.square()*moving[:,None];count+=moving
                reverse+=(velocity[:,1]<0)*moving;recover+=clock.recovering*moving
                trajectories.append(torch.cat([velocity,displacement,yaw[:,None]],-1).clone())
                alive.append(moving.clone())
            if step and step%1000==0:print('MATRIX_PROGRESS',tag,time,'crossed',float(crossed.float().mean()),'failed',int(failed.sum()),flush=True)
        mean=sums/count.clamp(min=1)[:,None]
        std=(squares/count.clamp(min=1)[:,None]-mean.square()).clamp(min=0.).sqrt()
        rms=(physics_sum/physics_count.clamp(min=1)[:,None]).sqrt()
        np.savez_compressed(out/f'{tag}_rollout.npz',trace=torch.stack(trajectories).cpu(),moving=torch.stack(alive).cpu(),
            joint_rms=rms.cpu(),joint_peak=heat.peak.cpu(),joint_count=physics_count.cpu())
        np.savez_compressed(out/f'{tag}_startup_probes.npz',observation_and_action=torch.stack(probes).cpu(),
            time=np.array(probe_times),post_step_failure=torch.stack(probe_failures).cpu(),
            body_contact_force_w=torch.stack(probe_contacts).cpu(),body_names=np.array(contact_sensor.body_names),
            layout=('SDK57x10,phase/blend/heading3,measured_joint_torque16/50,action16; oldest to newest; sampled every0.1s through12s' if velocity_history_frames else
                'SDK57,phase/blend/heading3,measured_joint_torque16/50,action16; sampled every0.1s through12s'))
        rows_out=[]
        for i,label in enumerate(labels):
            rows_out.append({**label,'crossed':bool(crossed[i]),'finished':bool(finished[i]),'failed':bool(failed[i]),
                'approached':bool(approached[i]),'completion_time_s':float(first_time[i]),'max_advance_m':float(max_advance[i]),
                'velocity_mean':mean[i].tolist(),'velocity_std':std[i].tolist(),
                'reverse_y_fraction':float(reverse[i]/count[i].clamp(min=1)),
                'recovery_fraction':float(recover[i]/count[i].clamp(min=1)),
                'joint_rms_nm':rms[i].tolist(),'moving_samples':int(count[i])})
        comparisons[tag]={'initial_hashes':hashes,'joint_names':robot.joint_names,'cases':rows_out,
            'crossed_fraction':float(crossed.float().mean()),'finished_fraction':float(finished.float().mean()),'failed_fraction':float(failed.float().mean())}
        (out/'matrix.json').write_text(json.dumps(comparisons,indent=2))
        print('MATRIX_RESULT',tag,{k:comparisons[tag][k] for k in ['crossed_fraction','finished_fraction','failed_fraction']},flush=True)
