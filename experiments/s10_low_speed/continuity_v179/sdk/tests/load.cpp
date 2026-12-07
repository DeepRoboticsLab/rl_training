#include <chrono>
#include <unordered_map>
#include "s10_policy_runner.hpp"
int main(int argc,char**argv){try{S10PolicyRunner runner("metadata_check",argv[1]);return 0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 3;}}
