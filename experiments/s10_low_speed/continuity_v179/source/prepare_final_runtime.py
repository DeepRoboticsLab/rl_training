"""Keep the verified lateral recovery and use cautious recovery when rotation dominates."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;HERE=ROOT/'round179';HERE.mkdir(exist_ok=True)
RULE='normalized_squared_commands_yaw_priority_recovery'
RECOVERY='smooth_yaw_dominance_saturates_at_equal_commands'
bridge=(ROOT/'round176/phase_onnx_bridge.py').read_text(encoding='utf-8')
old="            if self.cadence_v4:assert metadata.get('cadence_mixed_rule')=='normalized_squared_commands'"
new=f"""            if self.cadence_v4:
                assert metadata.get('cadence_mixed_rule') in ['normalized_squared_commands','{RULE}']
                if metadata.get('cadence_mixed_rule')=='{RULE}':
                    assert metadata.get('recovery_mixed_rule')=='{RECOVERY}'
                    for key in ['trigger_tilt','settle_tilt','filtered_trigger_tilt','filtered_settle_tilt','soft_blend_start','soft_blend_stop']:assert np.isfinite(float(metadata['yaw_extended_recovery_'+key]))
                else:assert 'recovery_mixed_rule' not in metadata"""
assert bridge.count(old)==1;bridge=bridge.replace(old,new)
old="        target=float(metadata.get('extended_recovery_'+key,default))\n        return default+value*(target-default)"
new=f"""        target=float(metadata.get('extended_recovery_'+key,default))
        if metadata.get('cadence_mixed_rule')=='{RULE}':
            y=max(0.,float(obs[7]));z=max(0.,float(obs[8]));u=float(np.clip(2.*z*z/max(y*y+z*z,1.e-12),0.,1.));u=u*u*(3.-2.*u)
            target=target+u*(float(metadata['yaw_extended_recovery_'+key])-target)
        return default+value*(target-default)"""
assert bridge.count(old)==1;bridge=bridge.replace(old,new);(HERE/'phase_onnx_bridge.py').write_text(bridge,encoding='utf-8')
clock=(ROOT/'round176/cadence_clock.py').read_text(encoding='utf-8')
old="        return default+weight*(float(self.metadata.get('extended_recovery_'+key,default if isinstance(default,(int,float)) else 0.))-default)"
new=f"""        target=float(self.metadata.get('extended_recovery_'+key,default if isinstance(default,(int,float)) else 0.))
        if self.metadata.get('cadence_mixed_rule')=='{RULE}':
            y=obs[:,7].double().clamp(min=0.);z=obs[:,8].double().clamp(min=0.)
            u=(2.*z.square()/(y.square()+z.square()).clamp(min=1.e-12)).clamp(0.,1.);u=u.square()*(3.-2.*u)
            target=target+u*(float(self.metadata['yaw_extended_recovery_'+key])-target)
        return default+weight*(target-default)"""
assert clock.count(old)==1;clock=clock.replace(old,new);(HERE/'cadence_clock.py').write_text(clock,encoding='utf-8')
cpp=(ROOT/'round176/sdk/s10_policy_runner.hpp').read_text(encoding='utf-8')
cpp=cpp.replace('adaptive_recovery_=false;','adaptive_recovery_=false, yaw_priority_recovery_=false;')
needle='    double extended_trigger_='
index=cpp.index(needle)
cpp=cpp[:index]+'    double yaw_extended_trigger_=.24,yaw_extended_settle_=.14,yaw_extended_filtered_trigger_=.09,yaw_extended_filtered_settle_=.05,yaw_extended_soft_start_=.07,yaw_extended_soft_stop_=.09;\n'+cpp[index:]
old='            if(history_clock_v4_ && (!mixed_rule || std::string(mixed_rule.get())!="normalized_squared_commands"))throw std::runtime_error("Version4 requires normalized squared command dominance");'
new=f'''            if(history_clock_v4_ && (!mixed_rule || (std::string(mixed_rule.get())!="normalized_squared_commands" && std::string(mixed_rule.get())!="{RULE}")))throw std::runtime_error("Version4 requires a supported command-dominance rule");
            yaw_priority_recovery_=history_clock_v4_ && mixed_rule && std::string(mixed_rule.get())=="{RULE}";
            auto recovery_rule=metadata.LookupCustomMetadataMapAllocated("recovery_mixed_rule",allocator);
            if(yaw_priority_recovery_ && (!recovery_rule || std::string(recovery_rule.get())!="{RECOVERY}"))throw std::runtime_error("Yaw-priority recovery requires its explicit dominance rule");
            if(recovery_rule && !yaw_priority_recovery_)throw std::runtime_error("Recovery dominance marker without matching version4 rule");'''
assert cpp.count(old)==1;cpp=cpp.replace(old,new)
needle='                if (adaptive_recovery_) {'
extra='''                if(yaw_priority_recovery_) {
                    yaw_extended_trigger_=read_continuous("yaw_extended_recovery_trigger_tilt");yaw_extended_settle_=read_continuous("yaw_extended_recovery_settle_tilt");
                    yaw_extended_filtered_trigger_=read_continuous("yaw_extended_recovery_filtered_trigger_tilt");yaw_extended_filtered_settle_=read_continuous("yaw_extended_recovery_filtered_settle_tilt");
                    yaw_extended_soft_start_=read_continuous("yaw_extended_recovery_soft_blend_start");yaw_extended_soft_stop_=read_continuous("yaw_extended_recovery_soft_blend_stop");
                    if(!(yaw_extended_trigger_>=.05 && yaw_extended_trigger_<=.5 && yaw_extended_settle_>0. && yaw_extended_settle_<yaw_extended_trigger_ &&
                        yaw_extended_filtered_trigger_>=.03 && yaw_extended_filtered_trigger_<=.3 && yaw_extended_filtered_settle_>0. && yaw_extended_filtered_settle_<yaw_extended_filtered_trigger_ &&
                        yaw_extended_soft_start_>0. && yaw_extended_soft_stop_>yaw_extended_soft_start_ && std::abs(yaw_extended_soft_stop_-yaw_extended_filtered_trigger_)<1.e-9))throw std::runtime_error("Invalid yaw-priority recovery limits");
                }
'''
assert cpp.count(needle)==1;cpp=cpp.replace(needle,extra+needle)
cpp=cpp.replace('AdaptiveRecoveryValue(const Vec3f& command,double base,double target)','AdaptiveRecoveryValue(const Vec3f& command,double base,double target,double yaw_target)')
needle='        if(!adaptive_recovery_)return base;'
extra='''        if(yaw_priority_recovery_) {
            const double y=std::max(0.,static_cast<double>(command(1))),z=std::max(0.,static_cast<double>(command(2)));
            const double u=std::clamp(2.*z*z/std::max(y*y+z*z,1.e-12),0.,1.);const double w=u*u*(3.-2.*u);
            target=target+w*(yaw_target-target);
        }
'''
assert cpp.count(needle)==1;cpp=cpp.replace(needle,needle+'\n'+extra)
replacements={
'settling ? extended_settle_ : extended_trigger_);':'settling ? extended_settle_ : extended_trigger_,settling ? yaw_extended_settle_ : yaw_extended_trigger_);',
'recovery_filtered_trigger_,extended_filtered_trigger_)':'recovery_filtered_trigger_,extended_filtered_trigger_,yaw_extended_filtered_trigger_)',
'recovery_filtered_settle_,extended_filtered_settle_)':'recovery_filtered_settle_,extended_filtered_settle_,yaw_extended_filtered_settle_)',
'recovery_soft_blend_start_,extended_soft_start_)':'recovery_soft_blend_start_,extended_soft_start_,yaw_extended_soft_start_)',
'recovery_soft_blend_stop_,extended_soft_stop_)':'recovery_soft_blend_stop_,extended_soft_stop_,yaw_extended_soft_stop_)'}
for old,new in replacements.items():assert cpp.count(old)==1,(old,cpp.count(old));cpp=cpp.replace(old,new)
(HERE/'sdk').mkdir(exist_ok=True);(HERE/'sdk/s10_policy_runner.hpp').write_text(cpp,encoding='utf-8')
for name in ['speed_audit.py','core_regression.py','probe_continuity.py','fidelity.py','round60_matrix.py','robust_s10.py']:
    (HERE/name).write_text((ROOT/'round176'/name).read_text(encoding='utf-8'),encoding='utf-8')
for name in ['matrix.sh','validate.sh']:
    text=(ROOT/'round176'/name).read_text(encoding='utf-8').replace('round176','round179');(HERE/name).write_text(text,encoding='utf-8',newline='\n')
text=(ROOT/'round176/retest_mixed.py').read_text(encoding='utf-8').replace("sys.path[:0]=[str(ROOT/'round176')","sys.path[:0]=[str(ROOT/'round179'),str(ROOT/'round176')")
(HERE/'retest_mixed.py').write_text(text,encoding='utf-8')
text=(ROOT/'round177/feedback_band.py').read_text(encoding='utf-8').replace("sys.path[:0]=[str(ROOT/'round176')","sys.path[:0]=[str(ROOT/'round179'),str(ROOT/'round176')").replace('round177_vector_cautious','round179_yaw_priority').replace("ROOT/'round177/feedback_band'","ROOT/'round179/feedback_band'")
(HERE/'feedback_band.py').write_text(text,encoding='utf-8')
print('YAW_PRIORITY_V4_RULE_READY_WITH_STRICT_OLD_SDK_REJECTION')
