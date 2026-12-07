/**
 * @file s10_policy_runner.hpp
 * @brief s10_policy_runner
 * @author Bo (Percy) Peng
 * @version 1.0
 * @date 2025-11-07
 * 
 * @copyright Copyright (c) 2025  DeepRobotics
 * 
 */

#pragma once
#define PI 3.14159265358979323846

#include "policy_runner_base.hpp"
#include <ctime>
#include <cmath>
#include <utility>
#include <deque>
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_c_api.h>

class S10PolicyRunner : public PolicyRunnerBase {
private:
    VecXf kp_, kd_;
    VecXf dof_default_eigen_policy, dof_default_eigen_robot;
    Vec3f max_cmd_vel_, gravity_direction = Vec3f(0., 0., -1.);
    VecXf dof_pos_default_;
    timespec system_time;

    const int motor_num = 16;
    int observation_dim = 57;
    std::deque<VecXf> sensor_history_;
    const int action_dim = 16;
    double agent_timestep = 0.02;
    float current_time;
    bool is_fallen = true;

    VecXf joint_pos_rl = VecXf(action_dim);// in rl squenece
    VecXf joint_vel_rl = VecXf(action_dim);
    
    const std::string policy_path_;

    float omega_scale_ = 0.25;
    float dof_vel_scale_ = 0.05;
    VecXf imu_w_eigen, base_acc_eigen, motor_p_eigen, motor_v_eigen,
          current_action_eigen, last_action_eigen, current_observation_, projected_gravity,
          tmp_action_eigen;

    RobotAction robot_action;
    std::vector<std::string> robot_order = {
        "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint", "fl_wheel_joint",
        "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint", "fr_wheel_joint",
        "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint", "hl_wheel_joint",
        "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint", "hr_wheel_joint"};


    std::vector<std::string> policy_order = {
        "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
        "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
        "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
        "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
        "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
    };


    std::vector<float> action_scale_robot = {0.125, 0.25, 0.25, 5,
                                             0.125, 0.25, 0.25, 5,
                                             0.125, 0.25, 0.25, 5,
                                             0.125, 0.25, 0.25, 5};


    Ort::SessionOptions session_options_;
    Ort::Session session_{nullptr};
    
    Ort::Env env_;
    std::vector<int> robot2policy_idx, policy2robot_idx;

    const char* input_names_[1] = {"obs"}; // must keep the same as model export
    const char* output_names_[1] = {"actions"};
    VecXf command;
    Ort::MemoryInfo memory_info{nullptr};
    std::array<int64_t, 2> input_observationShape = {1, 57};
    double lateral_elapsed_ = 0.0;
    double lateral_period_ = 1.0;
    double yaw_period_ = 1.0;
    double lateral_transition_ = 2.0;
    double lateral_heading_reference_ = 0.0;
    bool lateral_was_active_ = false;
    bool yaw_phase_enabled_ = false;
    bool continuous_phase_clock_ = false, continuous_mixed_clock_ = false;
    bool history_clock_v2_=false, history_clock_v3_=false, history_clock_v4_=false, adaptive_recovery_=false, yaw_priority_recovery_=false;
    double cadence_excess_=0.,cadence_power_=.6,cadence_max_ratio_=6.,cadence_fraction_=0.;
    float cadence_reference_=.05f,cadence_begin_=.05f,cadence_end_=.10f;
    float recovery_extension_begin_=.05f,recovery_extension_end_=.09f;
    double yaw_extended_trigger_=.24,yaw_extended_settle_=.14,yaw_extended_filtered_trigger_=.09,yaw_extended_filtered_settle_=.05,yaw_extended_soft_start_=.07,yaw_extended_soft_stop_=.09;
    double extended_trigger_=.42,extended_settle_=.22,extended_filtered_trigger_=.20,extended_filtered_settle_=.12,extended_soft_start_=.16,extended_soft_stop_=.20;
    float phase_command_min_=.005f, phase_command_max_=.15f, phase_other_max_=.01f;
    float range_y_on_=.08f, range_y_off_=.07f, range_yaw_on_=.13f, range_yaw_off_=.11f;
    double range_blend_=0., range_velocity_=0., range_omega_=3.;
    bool range_high_=false;
    bool reset_on_phase_mode_change_ = false;
    bool last_yaw_mode_ = false;
    bool recovery_enabled_ = false;
    bool preserve_heading_on_recovery_ = false;
    bool recovering_ = false;
    int recovery_settled_ticks_ = 0;
    int recovery_required_ticks_ = 15;
    double recovery_trigger_tilt_ = 0.18;
    double recovery_settle_tilt_ = 0.06;
    double recovery_settle_gyro_ = 0.4;
    double recovery_yaw_trigger_ = 0.3, recovery_yaw_settle_ = 0.22;
    double recovery_raw_blend_margin_ = 0.0;
    double recovery_soft_blend_start_ = 0.0, recovery_soft_blend_stop_ = 0.0;
    double recovery_filter_tau_ = 0.0;
    double recovery_filtered_trigger_ = 0.1;
    double recovery_filtered_settle_ = 0.06;
    bool recovery_filter_lateral_only_ = false;
    Eigen::Vector2d recovery_filtered_gravity_ = Eigen::Vector2d::Zero();
    
    float time_step = 0.;
    int stop_count = 1000;

public:
    S10PolicyRunner(const std::string &policy_name, const std::string &policy_path) :
            PolicyRunnerBase(policy_name), policy_path_(policy_path),env_(ORT_LOGGING_LEVEL_WARNING, "S10PolicyRunner"),
            session_options_{},
            session_{nullptr},
            memory_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {

        dof_default_eigen_policy.setZero(action_dim);
        dof_default_eigen_robot.setZero(action_dim);
        dof_default_eigen_policy << 0.05, -0.35,  0.65, 
                                    -0.05, -0.35,  0.65,  
                                    0.05,  0.35, -0.65,  
                                    -0.05,  0.35, -0.65, 
                                    0.0, 0.0, 0.0, 0.0;
        dof_default_eigen_robot << 0.05, -0.35,  0.65, 0.0,
                                   -0.05, -0.35,  0.65, 0.0,
                                   0.05,  0.35, -0.65, 0.0,
                                   -0.05,  0.35, -0.65, 0.0;
        SetDecimation(4);
        session_options_.SetIntraOpNumThreads(4);
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
        
        if (access(policy_path_.c_str(), F_OK) != 0) {
            std::cerr << "Model file not found: " << policy_path_ << std::endl;
            throw std::runtime_error("Model file missing");
            }

        // 加载模型
        session_ = Ort::Session(env_, policy_path_.c_str(), session_options_);
        const auto shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() != 2 || shape[0] != 1 || (shape[1] != 57 && shape[1] != 76 && shape[1] != 589 && shape[1] != 590)) {
            throw std::runtime_error("S10 policy requires obs [1,57], [1,76], [1,589] or [1,590]");
        }
        observation_dim = static_cast<int>(shape[1]);
        input_observationShape[1] = shape[1];
        if (observation_dim >= 76) {
            Ort::AllocatorWithDefaultOptions allocator;
            const auto metadata = session_.GetModelMetadata();
            if (observation_dim == 589 || observation_dim == 590) {
                auto frames = metadata.LookupCustomMetadataMapAllocated("velocity_history_frames", allocator);
                auto layout = metadata.LookupCustomMetadataMapAllocated("history_layout", allocator);
                history_clock_v2_=observation_dim==589 && layout && std::string(layout.get())=="9past57_then_current76_continuous_v2";
                history_clock_v3_=observation_dim==589 && layout && std::string(layout.get())=="9past57_then_current76_cadence_v3";
                history_clock_v4_=observation_dim==589 && layout && std::string(layout.get())=="9past57_then_current76_dominance_v4";
                if (!frames || std::string(frames.get()) != "10" || !layout ||
                    (!history_clock_v2_ && !history_clock_v3_ && !history_clock_v4_ && std::string(layout.get()) != (observation_dim==590 ? "9past57_then_current77" : "9past57_then_current76"))) {
                    throw std::runtime_error("History policy requires explicit ten-frame SDK57 layout metadata");
                }
            }
            auto period = metadata.LookupCustomMetadataMapAllocated("phase_period_s", allocator);
            auto transition = metadata.LookupCustomMetadataMapAllocated("phase_transition_s", allocator);
            if (!period || !transition) {
                throw std::runtime_error("Phase policy is missing clock metadata");
            }
            lateral_period_ = std::stod(period.get());
            lateral_transition_ = std::stod(transition.get());
            auto yaw_period = metadata.LookupCustomMetadataMapAllocated("yaw_phase_period_s", allocator);
            yaw_period_ = yaw_period ? std::stod(yaw_period.get()) : lateral_period_;
            auto reset_mode = metadata.LookupCustomMetadataMapAllocated("reset_on_phase_mode_change", allocator);
            reset_on_phase_mode_change_ = reset_mode && std::string(reset_mode.get()) == "1";
            if (!(lateral_period_ >= 0.2 && lateral_period_ <= 5.0 &&
                  lateral_transition_ >= 0.2 && lateral_transition_ <= 5.0 &&
                  yaw_period_ >= 0.2 && yaw_period_ <= 5.0)) {
                throw std::runtime_error("Phase policy clock metadata is out of range");
            }
            auto yaw_flag = metadata.LookupCustomMetadataMapAllocated("yaw_phase_enabled", allocator);
            yaw_phase_enabled_ = yaw_flag && std::string(yaw_flag.get()) == "1";
            auto continuous_flag = metadata.LookupCustomMetadataMapAllocated("continuous_phase_clock", allocator);
            continuous_phase_clock_=continuous_flag && std::string(continuous_flag.get())=="1";
            auto contract=metadata.LookupCustomMetadataMapAllocated("runtime_contract",allocator);
            if (contract && (!(history_clock_v2_ || history_clock_v3_ || history_clock_v4_) || std::string(contract.get())!=(history_clock_v4_ ? "s10_continuous_dominance_v4" : (history_clock_v3_ ? "s10_continuous_cadence_v3" : "s10_continuous_adaptive_v2")))) throw std::runtime_error("Unsupported S10 runtime contract");
            if ((history_clock_v2_ || history_clock_v3_ || history_clock_v4_) && (!contract || !continuous_phase_clock_)) throw std::runtime_error("Versioned history requires the continuous-clock contract");
            auto mixed_rule=metadata.LookupCustomMetadataMapAllocated("cadence_mixed_rule",allocator);
            if(history_clock_v4_ && (!mixed_rule || (std::string(mixed_rule.get())!="normalized_squared_commands" && std::string(mixed_rule.get())!="normalized_squared_commands_yaw_priority_recovery")))throw std::runtime_error("Version4 requires a supported command-dominance rule");
            yaw_priority_recovery_=history_clock_v4_ && mixed_rule && std::string(mixed_rule.get())=="normalized_squared_commands_yaw_priority_recovery";
            auto recovery_rule=metadata.LookupCustomMetadataMapAllocated("recovery_mixed_rule",allocator);
            if(yaw_priority_recovery_ && (!recovery_rule || std::string(recovery_rule.get())!="smooth_yaw_dominance_saturates_at_equal_commands"))throw std::runtime_error("Yaw-priority recovery requires its explicit dominance rule");
            if(recovery_rule && !yaw_priority_recovery_)throw std::runtime_error("Recovery dominance marker without matching version4 rule");
            if(mixed_rule && !history_clock_v4_)throw std::runtime_error("Command dominance requires version4 history");
            auto cadence_marker=metadata.LookupCustomMetadataMapAllocated("cadence_fraction",allocator);
            if(cadence_marker && !(history_clock_v3_ || history_clock_v4_))throw std::runtime_error("Cadence metadata requires version3 history");
            continuous_phase_clock_=continuous_flag && std::string(continuous_flag.get())=="1";
            if (continuous_phase_clock_) {
                auto read_continuous=[&](const char* key) {
                    auto value=metadata.LookupCustomMetadataMapAllocated(key,allocator);
                    if (!value) throw std::runtime_error("Missing continuous-clock metadata");
                    std::string token(value.get());size_t consumed=0;double result=std::stod(token,&consumed);
                    if (consumed!=token.size()) throw std::runtime_error("Invalid continuous-clock numeric token");
                    if (!std::isfinite(result)) throw std::runtime_error("Nonfinite continuous-clock metadata");
                    return result;
                };
                phase_command_min_=static_cast<float>(read_continuous("phase_command_min"));
                phase_command_max_=static_cast<float>(read_continuous("phase_command_max"));
                phase_other_max_=static_cast<float>(read_continuous("phase_other_command_max"));
                auto mixed=metadata.LookupCustomMetadataMapAllocated("continuous_mixed_clock",allocator);
                continuous_mixed_clock_=mixed && std::string(mixed.get())=="1";
                if (!(phase_command_min_>=0.f && phase_command_max_>phase_command_min_ && phase_command_max_<=1.f && phase_other_max_>0.f && phase_other_max_<=.2f)) throw std::runtime_error("Invalid continuous-clock domain");
                if (continuous_mixed_clock_ && std::abs(yaw_period_-lateral_period_)>1.e-6) throw std::runtime_error("Mixed continuous clock requires equal periods");
                auto adaptive=metadata.LookupCustomMetadataMapAllocated("adaptive_recovery",allocator);
                adaptive_recovery_=adaptive && std::string(adaptive.get())=="1";
                auto blend_version=metadata.LookupCustomMetadataMapAllocated("filter_blend_version",allocator);
                if ((history_clock_v2_ || history_clock_v3_ || history_clock_v4_) && (!adaptive_recovery_ || !blend_version || std::string(blend_version.get())!="2")) throw std::runtime_error("Version2 requires adaptive recovery and filter blend version2");
                if(history_clock_v2_ || history_clock_v3_ || history_clock_v4_) {
                    auto stride=metadata.LookupCustomMetadataMapAllocated("history_stride",allocator);
                    auto rate=metadata.LookupCustomMetadataMapAllocated("continuous_rate_reference",allocator);
                    if(phase_command_min_!=0.f || phase_command_max_!=.5f || phase_other_max_!=.06f ||
                       (stride && std::string(stride.get())!="1") || (rate && std::stod(rate.get())!=0.) ||
                       !yaw_phase_enabled_ || read_continuous("recovery_raw_blend_margin")<=0. ||
                       std::abs(read_continuous("control_period_s")-.02)>1.e-12)
                        throw std::runtime_error("Version2 graph fade/domain, history, or control-period invariant violated");
                }
                if(history_clock_v3_ || history_clock_v4_) {
                    cadence_reference_=static_cast<float>(read_continuous("cadence_y_reference"));
                    cadence_begin_=static_cast<float>(read_continuous("cadence_y_begin"));cadence_end_=static_cast<float>(read_continuous("cadence_y_end"));
                    cadence_max_ratio_=read_continuous("cadence_max_ratio");cadence_power_=read_continuous("cadence_power");cadence_fraction_=read_continuous("cadence_fraction");
                    if(cadence_reference_!=.05f || cadence_begin_!=.05f || cadence_end_!=.10f || !(cadence_max_ratio_>=1. && cadence_max_ratio_<=6. && cadence_power_>=.1 && cadence_power_<=1. && cadence_fraction_>=0. && cadence_fraction_<=1.))
                        throw std::runtime_error("Invalid version3 cadence domain or schedule");
                }
                if(yaw_priority_recovery_) {
                    yaw_extended_trigger_=read_continuous("yaw_extended_recovery_trigger_tilt");yaw_extended_settle_=read_continuous("yaw_extended_recovery_settle_tilt");
                    yaw_extended_filtered_trigger_=read_continuous("yaw_extended_recovery_filtered_trigger_tilt");yaw_extended_filtered_settle_=read_continuous("yaw_extended_recovery_filtered_settle_tilt");
                    yaw_extended_soft_start_=read_continuous("yaw_extended_recovery_soft_blend_start");yaw_extended_soft_stop_=read_continuous("yaw_extended_recovery_soft_blend_stop");
                    if(!(yaw_extended_trigger_>=.05 && yaw_extended_trigger_<=.5 && yaw_extended_settle_>0. && yaw_extended_settle_<yaw_extended_trigger_ &&
                        yaw_extended_filtered_trigger_>=.03 && yaw_extended_filtered_trigger_<=.3 && yaw_extended_filtered_settle_>0. && yaw_extended_filtered_settle_<yaw_extended_filtered_trigger_ &&
                        yaw_extended_soft_start_>0. && yaw_extended_soft_stop_>yaw_extended_soft_start_ && std::abs(yaw_extended_soft_stop_-yaw_extended_filtered_trigger_)<1.e-9))throw std::runtime_error("Invalid yaw-priority recovery limits");
                }
                if (adaptive_recovery_) {
                    if (!(history_clock_v2_ || history_clock_v3_ || history_clock_v4_) || !continuous_mixed_clock_ || reset_on_phase_mode_change_) throw std::runtime_error("Adaptive clock requires version2 mixed history without mode resets");
                    recovery_extension_begin_=static_cast<float>(read_continuous("recovery_extension_begin"));recovery_extension_end_=static_cast<float>(read_continuous("recovery_extension_end"));
                    extended_trigger_=read_continuous("extended_recovery_trigger_tilt");extended_settle_=read_continuous("extended_recovery_settle_tilt");
                    extended_filtered_trigger_=read_continuous("extended_recovery_filtered_trigger_tilt");extended_filtered_settle_=read_continuous("extended_recovery_filtered_settle_tilt");
                    extended_soft_start_=read_continuous("extended_recovery_soft_blend_start");extended_soft_stop_=read_continuous("extended_recovery_soft_blend_stop");
                    const double base_filter=read_continuous("recovery_filtered_trigger_tilt"),base_start=read_continuous("recovery_soft_blend_start"),base_stop=read_continuous("recovery_soft_blend_stop");
                    auto heading=metadata.LookupCustomMetadataMapAllocated("preserve_heading_on_recovery",allocator);
                    auto enabled=metadata.LookupCustomMetadataMapAllocated("recovery_enabled",allocator);
                    if (!heading || std::string(heading.get())!="1" || !enabled || std::string(enabled.get())!="1" || read_continuous("recovery_tilt_filter_tau_s")<=0. ||
                        !(recovery_extension_begin_>=0.f && recovery_extension_end_>recovery_extension_begin_ && recovery_extension_end_<phase_command_max_ &&
                          extended_trigger_>=.05 && extended_trigger_<=.5 && extended_settle_>0. && extended_settle_<extended_trigger_ &&
                          extended_filtered_trigger_>=.03 && extended_filtered_trigger_<=.3 && extended_filtered_settle_>0. && extended_filtered_settle_<extended_filtered_trigger_ &&
                          extended_soft_start_>0. && extended_soft_stop_>extended_soft_start_ && std::abs(extended_soft_stop_-extended_filtered_trigger_)<1.e-9 &&
                          base_start>0. && base_stop>base_start && std::abs(base_stop-base_filter)<1.e-9)) throw std::runtime_error("Invalid adaptive recovery or fade-before-reset invariant");
                }
                if (observation_dim==590) {
                    range_y_on_=static_cast<float>(read_continuous("range_y_on"));range_y_off_=static_cast<float>(read_continuous("range_y_off"));
                    range_yaw_on_=static_cast<float>(read_continuous("range_yaw_on"));range_yaw_off_=static_cast<float>(read_continuous("range_yaw_off"));
                    range_omega_=read_continuous("range_transition_omega");
                    if (!(range_y_off_>=0.f && range_y_on_>range_y_off_ && range_y_on_<phase_command_max_ && range_yaw_off_>=0.f && range_yaw_on_>range_yaw_off_ && range_yaw_on_<phase_command_max_ && range_omega_>.1 && range_omega_<=10.)) throw std::runtime_error("Invalid gait handover metadata");
                }
            } else if(observation_dim==590) throw std::runtime_error("590 policy requires continuous-clock contract");
            auto recovery_flag = metadata.LookupCustomMetadataMapAllocated("recovery_enabled", allocator);
            recovery_enabled_ = recovery_flag && std::string(recovery_flag.get()) == "1";
            auto preserve_heading = metadata.LookupCustomMetadataMapAllocated("preserve_heading_on_recovery", allocator);
            preserve_heading_on_recovery_ = preserve_heading && std::string(preserve_heading.get()) == "1";
            if (recovery_enabled_) {
                auto read = [&](const char* key) {
                    auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
                    if (!value) throw std::runtime_error("Missing recovery metadata");
                    return std::stod(value.get());
                };
                recovery_trigger_tilt_ = read("recovery_trigger_tilt");
                recovery_settle_tilt_ = read("recovery_settle_tilt");
                recovery_settle_gyro_ = read("recovery_settle_gyro");
                const double settle_s = read("recovery_settle_s");
                auto optional = [&](const char* key,double fallback) {
                    auto value=metadata.LookupCustomMetadataMapAllocated(key,allocator);
                    return value ? std::stod(value.get()) : fallback;
                };
                recovery_yaw_trigger_=optional("recovery_yaw_trigger_tilt",recovery_trigger_tilt_);
                recovery_yaw_settle_=optional("recovery_yaw_settle_tilt",recovery_settle_tilt_);
                recovery_raw_blend_margin_=optional("recovery_raw_blend_margin",0.0);
                recovery_soft_blend_start_=optional("recovery_soft_blend_start",0.0);
                recovery_soft_blend_stop_=optional("recovery_soft_blend_stop",0.0);
                if (!(recovery_yaw_trigger_>=0.05 && recovery_yaw_trigger_<=0.5 &&
                      recovery_yaw_settle_>0.0 && recovery_yaw_settle_<recovery_yaw_trigger_ &&
                      recovery_raw_blend_margin_>=0.0 && recovery_raw_blend_margin_<=0.2 &&
                      recovery_soft_blend_start_>=0.0 && recovery_soft_blend_stop_>=recovery_soft_blend_start_)) {
                    throw std::runtime_error("Smooth recovery metadata is out of range");
                }
                if (!(recovery_trigger_tilt_ >= 0.05 && recovery_trigger_tilt_ <= 0.5 &&
                      recovery_settle_tilt_ > 0.0 && recovery_settle_tilt_ < recovery_trigger_tilt_ &&
                      recovery_settle_gyro_ > 0.0 && recovery_settle_gyro_ <= 5.0 &&
                      settle_s >= 0.02 && settle_s <= 5.0)) {
                    throw std::runtime_error("Recovery metadata is out of range");
                }
                recovery_required_ticks_ = static_cast<int>(std::round(settle_s / agent_timestep));
                auto filter_tau = metadata.LookupCustomMetadataMapAllocated("recovery_tilt_filter_tau_s", allocator);
                if (filter_tau) {
                    recovery_filter_tau_ = std::stod(filter_tau.get());
                    recovery_filtered_trigger_ = read("recovery_filtered_trigger_tilt");
                    recovery_filtered_settle_ = read("recovery_filtered_settle_tilt");
                    auto lateral_only = metadata.LookupCustomMetadataMapAllocated("recovery_filter_lateral_only", allocator);
                    recovery_filter_lateral_only_ = lateral_only && std::string(lateral_only.get()) == "1";
                    if (!(recovery_filter_tau_ >= 0.05 && recovery_filter_tau_ <= 5.0 &&
                          recovery_filtered_trigger_ >= 0.03 && recovery_filtered_trigger_ <= 0.3 &&
                          recovery_filtered_settle_ > 0.0 && recovery_filtered_settle_ < recovery_filtered_trigger_)) {
                        throw std::runtime_error("Filtered recovery metadata is out of range");
                    }
                }
            }
        }
        kp_ = Vec4f(80, 80, 80, 0.).replicate(4, 1);
        kd_ = Vec4f(2, 2, 2, 0.8).replicate(4, 1);
        
        robot2policy_idx = generate_permutation(robot_order, policy_order);
        policy2robot_idx = generate_permutation(policy_order, robot_order);
        // for (int i = 0; i < action_dim; ++i){
        //     std::cout << "robot2policy_idx[" << i << "]: " << robot2policy_idx[i] << std::endl;
        //     std::cout << "policy2robot_idx[" << i << "]: " << policy2robot_idx[i] << std::endl;
        // }

        robot_action.kp = kp_;
        robot_action.kd = kd_;
        robot_action.tau_ff = VecXf::Zero(motor_num);
        robot_action.goal_joint_pos = VecXf::Zero(motor_num);
        robot_action.goal_joint_vel = VecXf::Zero(motor_num);


        current_observation_.setZero(observation_dim);
        last_action_eigen.setZero(action_dim);
        tmp_action_eigen.setZero(action_dim);
        current_action_eigen.setZero(action_dim);

        memory_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
    }

    ~S10PolicyRunner() override = default;

    std::vector<int> generate_permutation(
        const std::vector<std::string>& from, 
        const std::vector<std::string>& to, 
        int default_index = 0) 
    {
        std::unordered_map<std::string, int> idx_map;
        for (int i = 0; i < from.size(); ++i) {
            idx_map[from[i]] = i;
        }

        std::vector<int> perm;
        for (const auto& name : to) {
            auto it = idx_map.find(name);
            if (it != idx_map.end()) {
                perm.push_back(it->second);
            } else {
                perm.push_back(default_index);  // 如果找不到，就填默认值
            }
        }

        return perm;
    }

    void DisplayPolicyInfo(){}

    void OnEnter() {
        run_cnt_ = 0;
        cmd_vel_input_.setZero();
        last_action_eigen.setZero(action_dim);
        tmp_action_eigen.setZero(action_dim);
        motor_p_eigen.setZero(12);
        motor_v_eigen.setZero(motor_num);
        lateral_elapsed_ = 0.0;
        lateral_heading_reference_ = 0.0;
        lateral_was_active_ = false;
        last_yaw_mode_ = false;
        recovering_ = false;
        recovery_settled_ticks_ = 0;
        recovery_filtered_gravity_.setZero();
        sensor_history_.clear();
        range_blend_=0.;range_velocity_=0.;range_high_=false;
    }

    int GetObservationDimension() const { return observation_dim; }
    const VecXf& GetLastObservation() const { return current_observation_; }

    VecXf Onnx_infer(VecXf current_observation){
        
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info,
            current_observation.data(),
            current_observation.size(),
            input_observationShape.data(), 
            input_observationShape.size()
        );

        std::vector<Ort::Value> inputs;
        inputs.emplace_back(std::move(input_tensor));  // 避免拷贝构造
        
        auto outputs = session_.Run(
            Ort::RunOptions{nullptr},
            input_names_,
            inputs.data(),
            1,
            output_names_,
            1
        );

        float* action_data = outputs[0].GetTensorMutableData<float>();
        Eigen::Map<Eigen::VectorXf> action_map(action_data, action_dim);
        return VecXf(action_map);  // 返回一个Eigen向量的副本
    }

    double AdaptiveRecoveryValue(const Vec3f& command,double base,double target,double yaw_target) const {
        if(!adaptive_recovery_)return base;
        if(yaw_priority_recovery_) {
            const double y=std::max(0.,static_cast<double>(command(1))),z=std::max(0.,static_cast<double>(command(2)));
            const double u=std::clamp(2.*z*z/std::max(y*y+z*z,1.e-12),0.,1.);const double w=u*u*(3.-2.*u);
            target=target+w*(yaw_target-target);
        }

        const double speed=std::max(0.,std::max(static_cast<double>(command(1)),static_cast<double>(command(2))));
        double blend=std::clamp((speed-static_cast<double>(recovery_extension_begin_))/(static_cast<double>(recovery_extension_end_)-static_cast<double>(recovery_extension_begin_)),0.,1.);
        blend=blend*blend*(3.-2.*blend);return base+blend*(target-base);
    }
    double CadenceRate(const VecXf& value) const {
        auto smooth=[](double v){const double u=std::clamp(v,0.,1.);return u*u*(3.-2.*u);};
        const double y=static_cast<double>(value(1)),z=static_cast<double>(value(2)),x=static_cast<double>(value(0));
        const double gate=smooth((y-static_cast<double>(cadence_begin_))/(static_cast<double>(cadence_end_)-static_cast<double>(cadence_begin_)));
        const double yaw_domain=history_clock_v4_ ? y*y/std::max(y*y+z*z,1.e-12) : smooth((static_cast<double>(.02f)-std::abs(z))/static_cast<double>(.01f));
        const double domain=yaw_domain*smooth((static_cast<double>(.06f)-std::abs(x))/static_cast<double>(.03f));
        const double schedule=smooth(cadence_fraction_);
        const double rate=std::pow(std::clamp(y/static_cast<double>(cadence_reference_),1.,cadence_max_ratio_),cadence_power_);
        return 1.+schedule*gate*domain*(rate-1.);
    }

    double RecoveryThreshold(const Vec3f& command,bool yaw_mode,bool settling) const {
        const double lateral=settling ? recovery_settle_tilt_ : recovery_trigger_tilt_;
        const double turning=settling ? recovery_yaw_settle_ : recovery_yaw_trigger_;
        if (!continuous_mixed_clock_)return yaw_mode ? turning : lateral;
        const double y=std::max(0.,static_cast<double>(command(1))),z=std::max(0.,static_cast<double>(command(2)));
        const double fraction=z/std::max(y+z,1.e-12);
        return AdaptiveRecoveryValue(command,lateral+fraction*(turning-lateral),settling ? extended_settle_ : extended_trigger_,settling ? yaw_extended_settle_ : yaw_extended_trigger_);
    }
    RobotAction getRobotAction(const RobotBasicState &ro, const UserCommand &uc) {

        Vec3f base_omgea = ro.base_omega * omega_scale_;
        Vec3f projected_gravity = ro.base_rot_mat.inverse() * gravity_direction;
        Vec3f command = Vec3f(uc.forward_vel_scale * 1.5, uc.side_vel_scale * 0.5, uc.turnning_vel_scale * 0.6);

        for (int i = 0; i < action_dim; ++i){
            joint_pos_rl(i) = ro.joint_pos(robot2policy_idx[i]);
            joint_vel_rl(i) = ro.joint_vel(robot2policy_idx[i]) * dof_vel_scale_;
        }
        joint_pos_rl.segment(12, 4).setZero();

        joint_pos_rl -= dof_default_eigen_policy;
        current_observation_.head(57)<<base_omgea,
                              projected_gravity, 
                              command, 
                              joint_pos_rl, 
                              joint_vel_rl, 
                              last_action_eigen;

        if (observation_dim >= 76) {
            if (recovery_filter_tau_ > 0.0) {
                const double alpha = agent_timestep / (recovery_filter_tau_ + agent_timestep);
                recovery_filtered_gravity_ += alpha * (projected_gravity.head<2>().cast<double>() - recovery_filtered_gravity_);
            }
            // These are SI commands after the existing joystick/DDS scaling.
            bool lateral = command(1) > 0.005f && command(1) < 0.15f &&
                                 std::abs(command(0)) < 0.01f && std::abs(command(2)) < 0.01f;
            bool yaw_mode = yaw_phase_enabled_ && command(2) > 0.005f && command(2) < 0.15f &&
                                  std::abs(command(0)) < 0.01f && std::abs(command(1)) < 0.01f;
            if (continuous_phase_clock_) {
                lateral=command(1)>phase_command_min_ && command(1)<phase_command_max_ && std::abs(command(0))<phase_other_max_ && std::abs(command(2))<phase_other_max_;
                yaw_mode=yaw_phase_enabled_ && command(2)>phase_command_min_ && command(2)<phase_command_max_ && std::abs(command(0))<phase_other_max_ && std::abs(command(1))<phase_other_max_;
                if (continuous_mixed_clock_) {
                    lateral=command(1)>phase_command_min_ && command(1)<phase_command_max_ && std::abs(command(0))<phase_other_max_ && command(2)>-.02f;
                    yaw_mode=yaw_phase_enabled_ && command(2)>phase_command_min_ && command(2)<phase_command_max_ && std::abs(command(0))<phase_other_max_ && command(1)>-.02f;
                }
            }
            const bool active = run_cnt_ >= 150 && (lateral || yaw_mode);
            const double yaw = std::atan2(ro.base_rot_mat(1, 0), ro.base_rot_mat(0, 0));
            if (!active) {
                lateral_elapsed_ = 0.0;
                lateral_was_active_ = false;
                recovering_ = false;
                recovery_settled_ticks_ = 0;
            } else if (!lateral_was_active_ || (reset_on_phase_mode_change_ && yaw_mode != last_yaw_mode_)) {
                lateral_elapsed_ = 0.0;
                lateral_heading_reference_ = yaw;
                lateral_was_active_ = true;
            } else {
                lateral_elapsed_ += agent_timestep;
                if (yaw_phase_enabled_) lateral_heading_reference_ += command(2) * agent_timestep;
            }
            if (active && recovery_enabled_) {
                const double trigger=RecoveryThreshold(command,yaw_mode,false);
                const double settle=RecoveryThreshold(command,yaw_mode,true);
                const double tilt = projected_gravity.head<2>().norm();
                const double positive_y=std::max(0.,static_cast<double>(command(1))),positive_z=std::max(0.,static_cast<double>(command(2)));
                const double filter_weight=continuous_mixed_clock_ && recovery_filter_lateral_only_ ? positive_y/std::max(positive_y+positive_z,1.e-12) : 1.;
                const bool use_filter = recovery_filter_tau_ > 0.0 && (continuous_mixed_clock_ || !recovery_filter_lateral_only_ || !yaw_mode);
                const double filtered_tilt = recovery_filtered_gravity_.norm()*filter_weight;
                if (tilt > trigger || (use_filter && filtered_tilt > AdaptiveRecoveryValue(command,recovery_filtered_trigger_,extended_filtered_trigger_,yaw_extended_filtered_trigger_))) {
                    recovering_ = true;
                    recovery_settled_ticks_ = 0;
                }
                if (recovering_) {
                    lateral_elapsed_ = 0.0;
                    if (!preserve_heading_on_recovery_) lateral_heading_reference_ = yaw;
                    const bool quiet = tilt < settle && ro.base_omega.head<2>().norm() < recovery_settle_gyro_ &&
                        (!use_filter || filter_weight==0. || filtered_tilt < AdaptiveRecoveryValue(command,recovery_filtered_settle_,extended_filtered_settle_,yaw_extended_filtered_settle_));
                    recovery_settled_ticks_ = quiet ? recovery_settled_ticks_ + 1 : 0;
                    if (recovery_settled_ticks_ >= recovery_required_ticks_) {
                        recovering_ = false;
                        recovery_settled_ticks_ = 0;
                    }
                }
            }
            last_yaw_mode_ = yaw_mode;
            double phase = std::fmod(lateral_elapsed_ / (yaw_mode ? yaw_period_ : lateral_period_), 1.0);
            if(history_clock_v3_ || history_clock_v4_) {
                const double period=yaw_mode ? yaw_period_ : lateral_period_;
                if(!active || lateral_elapsed_==0.)cadence_excess_=0.;
                else cadence_excess_=std::fmod(cadence_excess_+agent_timestep*(CadenceRate(command)-1.)/period,1.);
                phase=std::fmod(lateral_elapsed_/period+cadence_excess_,1.);
            }
            const double progress = std::max(0.0, std::min(1.0, lateral_elapsed_ / lateral_transition_));
            double blend = progress * progress * (3.0 - 2.0 * progress);
            if (recovery_enabled_ && recovery_raw_blend_margin_>0.0) {
                const double trigger=RecoveryThreshold(command,yaw_mode,false);
                const double factor=std::max(0.0,std::min(1.0,(trigger-projected_gravity.head<2>().norm())/recovery_raw_blend_margin_));
                blend*=factor*factor*(3.0-2.0*factor);
            }
            if (recovery_enabled_ && recovery_filter_tau_>0.0 && (continuous_mixed_clock_ || !recovery_filter_lateral_only_ || !yaw_mode) &&
                recovery_soft_blend_stop_>recovery_soft_blend_start_ && recovery_soft_blend_start_>0.0) {
                const double start=AdaptiveRecoveryValue(command,recovery_soft_blend_start_,extended_soft_start_,yaw_extended_soft_start_);
                const double stop=AdaptiveRecoveryValue(command,recovery_soft_blend_stop_,extended_soft_stop_,yaw_extended_soft_stop_);
                const double positive_y=std::max(0.,static_cast<double>(command(1))),positive_z=std::max(0.,static_cast<double>(command(2)));
                const double filter_weight=continuous_mixed_clock_ && recovery_filter_lateral_only_ ? positive_y/std::max(positive_y+positive_z,1.e-12) : 1.;
                const double effective_tilt=recovery_filtered_gravity_.norm()*(adaptive_recovery_ ? filter_weight : 1.);
                const double factor=std::max(0.0,std::min(1.0,(stop-effective_tilt)/(stop-start)));
                blend*=adaptive_recovery_ ? factor*factor*(3.0-2.0*factor) : 1.-filter_weight+filter_weight*factor*factor*(3.0-2.0*factor);
            }
            const double difference = yaw - lateral_heading_reference_;
            const double heading = active ? std::max(-0.5, std::min(0.5,
                std::atan2(std::sin(difference), std::cos(difference)))) : 0.0;
            current_observation_.segment(57, 3) << static_cast<float>(phase),
                static_cast<float>(blend), static_cast<float>(heading);
            if (ro.joint_tau.size() != motor_num) {
                throw std::runtime_error("Phase policy requires 16 measured joint torques");
            }
            for (int i = 0; i < action_dim; ++i) {
                current_observation_(60 + i) = ro.joint_tau(robot2policy_idx[i]) * 0.02f;
            }
        }

        if (observation_dim==590) {
            if(command(1)>range_y_on_ || command(2)>range_yaw_on_)range_high_=true;
            else if(command(1)<range_y_off_ && command(2)<range_yaw_off_)range_high_=false;
            const double acceleration=range_omega_*range_omega_*(static_cast<double>(range_high_)-range_blend_)-2.*range_omega_*range_velocity_;
            range_velocity_+=agent_timestep*acceleration;
            range_blend_=std::clamp(range_blend_+agent_timestep*range_velocity_,0.,1.);
            current_observation_(76)=static_cast<float>(range_blend_);
        }
        if (observation_dim == 589 || observation_dim == 590) {
            const int frame_dimension=observation_dim==590 ? 77 : 76;
            const VecXf frame = current_observation_.head(frame_dimension);
            if (sensor_history_.empty()) {
                for (int i=0; i<9; ++i) sensor_history_.push_back(frame.head(57));
            }
            for (int i=0; i<9; ++i) current_observation_.segment(i*57,57)=sensor_history_[i];
            current_observation_.tail(frame_dimension)=frame;
            sensor_history_.pop_front();
            sensor_history_.push_back(frame.head(57));
        }
        current_action_eigen = Onnx_infer(current_observation_);
        last_action_eigen = current_action_eigen;

        if (run_cnt_ < 150){
            float ratio = run_cnt_/ 150.0;
            current_action_eigen *= ratio; 
            robot_action.kp = kp_ * (0.2 + 0.8 * ratio);
            robot_action.kd = kd_ * 1.5;
        }
        else{
            robot_action.kp = kp_;
            robot_action.kd = kd_;
        }

        
        for (int i = 0; i < action_dim; ++i){
            tmp_action_eigen(i) = current_action_eigen(policy2robot_idx[i]);
            tmp_action_eigen(i) *= action_scale_robot[i];
        }
        tmp_action_eigen += dof_default_eigen_robot;
        
        for (int i = 0; i < 4; ++i){
            robot_action.goal_joint_pos.segment(i*4, 3) = tmp_action_eigen.segment(i*4, 3);
            robot_action.goal_joint_vel(i*4+3) = tmp_action_eigen(i*4+3);
        }

        
        ++run_cnt_;
        ++time_step;
        return robot_action;
    }

    void setDefaultJointPos(const VecXf& pos){
        dof_pos_default_.setZero(motor_num); 
        for(int i=0;i<motor_num;++i) {
            dof_pos_default_(i) = pos(i);
        }
    }

    double getCurrentTime() {
        clock_gettime(1, &system_time);
        return system_time.tv_sec + system_time.tv_nsec / 1e9;
    }
};
