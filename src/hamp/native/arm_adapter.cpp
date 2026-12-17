#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/base/SpaceInformation.h>
#include <ompl/base/MotionValidator.h>
#include <ompl/base/goals/GoalStates.h>
#include <ompl/base/ProblemDefinition.h>
#include <ompl/base/PlannerData.h>
#include <ompl/geometric/planners/prm/PRM.h>
#include <ompl/geometric/PathGeometric.h>
#include <ompl/util/RandomNumbers.h>
#include <ompl/util/Console.h>
#include <vector>
#include <cstring>
namespace ob=ompl::base;namespace og=ompl::geometric;
using SV=int(*)(const double*);using MVF=int(*)(const double*,const double*);using STOP=int(*)();using SOL=void(*)(const double*,int);
const double* values(const ob::State*s){return s->as<ob::RealVectorStateSpace::StateType>()->values;}
struct Motion:ob::MotionValidator{
 MVF cb;Motion(const ob::SpaceInformationPtr&s,MVF f):MotionValidator(s),cb(f){}
 bool checkMotion(const ob::State*a,const ob::State*b)const override{return cb(values(a),values(b))!=0;}
 bool checkMotion(const ob::State*a,const ob::State*b,std::pair<ob::State*,double>&last)const override{bool ok=checkMotion(a,b);last.second=ok?1.:0.;if(last.first)si_->copyState(last.first,ok?b:a);return ok;}
};
class ArmPRM : public og::PRM {
public:
 using og::PRM::PRM;
 using og::PRM::addMilestone;
 using og::PRM::sameComponent;
 using og::PRM::constructSolution;
};
extern "C" int solve_arm(const double*lo,const double*hi,const double*start,const double*goals,int ng,unsigned seed,SV sv,MVF mv,STOP stop,SOL sol,double*stats){
 try{
  ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);static bool seeded=false;if(!seeded){ompl::RNG::setSeed(seed);seeded=true;}
  auto space=std::make_shared<ob::RealVectorStateSpace>(6);ob::RealVectorBounds bounds(6);for(int i=0;i<6;i++){bounds.setLow(i,lo[i]);bounds.setHigh(i,hi[i]);}space->setBounds(bounds);
  auto si=std::make_shared<ob::SpaceInformation>(space);si->setStateValidityChecker([sv](const ob::State*s){return sv(values(s))!=0;});si->setMotionValidator(std::make_shared<Motion>(si,mv));si->setup();
  auto p=std::make_shared<ob::ProblemDefinition>(si);auto goal=std::make_shared<ob::GoalStates>(si);goal->setThreshold(1e-9);auto s=si->allocState();std::memcpy(s->as<ob::RealVectorStateSpace::StateType>()->values,start,6*sizeof(double));p->addStartState(s);
  for(int k=0;k<ng;k++){std::memcpy(s->as<ob::RealVectorStateSpace::StateType>()->values,goals+6*k,6*sizeof(double));goal->addState(s);}si->freeState(s);p->setGoal(goal);
  ArmPRM planner(si);
  planner.setMaxNearestNeighbors(5);
  planner.setProblemDefinition(p);planner.setup();
  auto from=planner.addMilestone(si->cloneState(p->getStartState(0)));
  std::vector<ArmPRM::Vertex> targets;
  for (int i=0;i<ng && !stop();++i) targets.push_back(planner.addMilestone(si->cloneState(goal->getState(i))));
  auto sampler=si->allocStateSampler();
  while(!stop()){
   for(auto target:targets) if(planner.sameComponent(from,target)){
    auto path=planner.constructSolution(from,target);
    auto geometric=path->as<og::PathGeometric>();std::vector<double> flat;
    for(auto q:geometric->getStates())flat.insert(flat.end(),values(q),values(q)+6);
    stats[0]=planner.milestoneCount(); stats[1]=planner.edgeCount();
    sol(flat.data(),geometric->getStateCount());return 1;
   }
   auto sample=si->allocState();sampler->sampleUniform(sample);
   if(si->isValid(sample))planner.addMilestone(sample);else si->freeState(sample);
  }
  stats[0]=planner.milestoneCount();stats[1]=planner.edgeCount();
  return 0;
 }catch(const std::exception&e){fprintf(stderr,"arm adapter error: %s\n",e.what());return -1;}
}
