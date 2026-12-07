// Published SDK boundary replay, synthetic state only; no robot interface.
#include <chrono>
#include <unordered_map>
#include <fstream>
#include <iomanip>
#include "s10_policy_runner.hpp"

int main(int argc,char**argv){
    if(argc!=3 && argc!=4)return 2;
    S10PolicyRunner runner("v120_boundary_audit",argv[1]);runner.OnEnter();
    const int dimension=runner.GetObservationDimension();
    RobotBasicState state;
    state.joint_pos<<.05,-.35,.65,0.,-.05,-.35,.65,0.,.05,.35,-.65,0.,-.05,.35,-.65,0.;
    UserCommand command;
    std::ofstream trace(argv[2]);trace<<std::setprecision(9);
    for(int step=0;step<12200;++step){
        double t=step*.02;
        double roll=.01*std::sin(t*.5);
        if(step>=7600) {double u=(step%200)/200.;roll=.58*(1.-std::cos(2.*3.141592653589793*u))*.5;}
        state.base_rot_mat=(Eigen::AngleAxisf(.02*std::sin(t*.3),Vec3f::UnitZ())*Eigen::AngleAxisf(roll,Vec3f::UnitX())).toRotationMatrix();
        state.base_omega<<0.,0.,.006*std::cos(t*.3);
        for(int i=0;i<16;++i){state.joint_vel(i)=.01*std::sin(t+i);state.joint_tau(i)=i*.2f;}
        float x=0.f,y=0.f,z=0.f;
        switch(step/200){
            case 1:y=.1499f;break;case 2:y=.1501f;break;case 3:y=.1499f;break;
            case 4:y=.05f;x=.0099f;break;case 5:y=.05f;x=.0101f;break;
            case 6:z=.1499f;break;case 7:z=.1501f;break;
            case 8:y=.0051f;break;case 9:y=.0049f;break;
            case 10:x=.1499f;break;case 11:x=.1501f;break;
            case 12:y=.0799f;break;case 13:y=.0801f;break;case 14:z=.1299f;break;
            case 15:z=.1301f;break;case 16:y=.07f;break;case 17:z=.11f;break;
            case 18:y=.05f;z=.0099f;break;case 19:y=.05f;z=.0101f;break;
            case 20:y=.05f;x=.0599f;break;case 21:y=.05f;x=.0601f;break;
            case 22:y=.4999f;break;case 23:y=.5001f;break;
            case 24:y=.05f;z=.05f;break;
            case 25:y=.0549f;break;case 26:y=.055f;break;case 27:y=.0551f;break;
            case 28:y=.0649f;break;case 29:y=.065f;break;case 30:y=.0651f;break;
            case 31:z=.0999f;break;case 32:z=.1f;break;case 33:z=.1001f;break;
            case 34:z=.1099f;break;case 35:z=.11f;break;case 36:z=.1101f;break;
            case 38:y=.05f;break;case 39:y=.075f;break;case 40:y=.09f;break;
            case 41:z=.05f;break;case 42:z=.075f;break;case 43:z=.15f;break;
            case 44:y=.075f;z=.01f;break;case 45:y=.05f;z=.05f;break;
            case 46:y=.01f;z=.075f;break;case 47:y=.075f;z=.075f;break;
            case 48:y=.0499f;break;case 49:y=.0501f;break;case 50:y=.0901f;break;
            case 51:y=.3f;z=.0099f;break;case 52:y=.3f;z=.0101f;break;
            case 53:y=.3f;z=.0199f;break;case 54:y=.3f;z=.0201f;break;
            case 55:y=.3f;z=.075f;break;case 56:y=.075f;z=.3f;break;
            case 57:y=.025f;z=.3f;break;case 58:y=.15f;z=.15f;break;
            case 59:y=.3f;z=-.0199f;break;case 60:y=.3f;z=-.0201f;break;default:break;
        }
        if(argc==4 && step>=1000 && step<1100){x=.01f;y=.05f;z=0.f;}
        if(argc==4 && std::string(argv[3])=="startup" && step<200){x=0.f;y=.05f;z=0.f;}
        command.forward_vel_scale=x/1.5f;command.side_vel_scale=y/.5f;command.turnning_vel_scale=z/.6f;
        auto target=runner.getRobotAction(state,command).ConvertToMat();
        if(!target.allFinite())return 4;
        trace<<step;
        const auto& obs=runner.GetLastObservation();
        for(int i=0;i<dimension;++i)trace<<","<<obs(i);
        for(int i=0;i<16;++i)trace<<","<<target(i,1)<<","<<target(i,3);
        trace<<"\n";
    }
    std::cout<<"NATIVE_ADAPTIVE_REPLAY_COMPLETE 12200"<<std::endl;
}

