// Offline synthetic-state test only. No ROS, DDS, network or robot interface.
#include <chrono>
#include <unordered_map>
#include <fstream>
#include <iomanip>
#include <algorithm>
#define S10PolicyRunner OriginalS10PolicyRunner
#include "original/s10_policy_runner.hpp"
#undef S10PolicyRunner
#include "s10_policy_runner.hpp"

int main(int argc,char**argv){
    if(argc!=2)return 2;
    OriginalS10PolicyRunner mapped("mapped",argv[1]);
    S10PolicyRunner patched("patched",argv[1]);
    mapped.OnEnter();patched.OnEnter();
    RobotBasicState state;
    state.joint_pos<<.05,-.35,.65,0.,-.05,-.35,.65,0.,.05,.35,-.65,0.,-.05,.35,-.65,0.;
    UserCommand command, transformed;
    float max_error=0.f, outside_error=0.f;
    for(int step=0;step<900;++step){
        double t=step*.02;
        state.base_rot_mat=(Eigen::AngleAxisf(.01*std::sin(t),Vec3f::UnitZ())).toRotationMatrix();
        state.base_omega<<0.,0.,.01*std::cos(t);
        for(int i=0;i<16;++i)state.joint_vel(i)=.01*std::sin(t+i);
        command.forward_vel_scale=step<150?0.f:(step<300?.05f/1.5f:(step<450?-.05f:0.f));
        command.side_vel_scale=step>=450 && step<600?.05f/.5f:0.f;
        command.turnning_vel_scale=step>=600 && step<750?.05f/.6f:(step>=750?.5f:0.f);
        transformed=command;
        transformed.forward_vel_scale=S10PolicyRunner::LowSpeedAssist(command.forward_vel_scale,.07f,.05f,.07f,true);
        transformed.side_vel_scale=S10PolicyRunner::LowSpeedAssist(command.side_vel_scale,.56f,.12f,.20f,false);
        transformed.turnning_vel_scale=S10PolicyRunner::LowSpeedAssist(command.turnning_vel_scale,.60f,.12f,.20f,false);
        auto a=mapped.getRobotAction(state,transformed).ConvertToMat();
        auto b=patched.getRobotAction(state,command).ConvertToMat();
        if(!a.allFinite()||!b.allFinite())return 3;
        max_error=std::max(max_error,(a-b).cwiseAbs().maxCoeff());
        if(step<150 || (step>=300 && step<450) || step>=750){
            outside_error=std::max(outside_error,std::max(std::abs(command.forward_vel_scale-transformed.forward_vel_scale),std::max(std::abs(command.side_vel_scale-transformed.side_vel_scale),std::abs(command.turnning_vel_scale-transformed.turnning_vel_scale))));
        }
    }
    std::cout<<"{\"samples\":900,\"patched_vs_mapped_factory_target_max_error\":"<<std::setprecision(10)<<max_error
        <<",\"zero_negative_outside_mapping_error\":"<<outside_error<<",\"robot_connected\":false}"<<std::endl;
    return max_error<1e-4f && outside_error==0.f?0:4;
}
