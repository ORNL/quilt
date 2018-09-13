#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "IO/CollectiveSingleFile.h"
#include "GlobalVariables.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "FDM/ENO2.h"
#include "FDM/Upwind1.h"
#include "FDM/Upwind2.h"
#include "analysis/Hedron.h"
#include "init/OneCylinder.h"

const int NX=20, NY=20, NZ=1;
const size_t NP = NX*NY*NZ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;
double simtime;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;
  
  param.set("px","2");
  param.set("py","2");
  param.set("pz","1");
  param.set("delx","0.1");
  param.set("dely","0.1");
  param.set("delz","0.1");
  param.set("periodic_x","true");
  param.set("periodic_y","true");
  param.set("periodic_z","true");
  if(globalcomm.rank()==0) param.print();

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  float delx=param.getfloat("delx");
  float dely=param.getfloat("dely");
  float delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*NX*px, -0.5*dely*NY*py, -0.5*delz*NZ*pz, delx, dely, delz);

// Init and write "F"
  Yarn::ScalarFieldType F1 ("F1" , NP);
  Yarn::ScalarFieldType F  ("F"  , NP);
  Yarn::ScalarFieldType D  ("D"  , NP);

  const double R=0.49786;
  const double pi=4.0*atan(1.0);
  initOneCylinder(NP,NX,NY,NZ,F1,0.49786);

  const double Ai=pi*R*R;
  if(globalcomm.rank()==0) printf("Initial area= % 6e\n", Ai);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { F(n)=F1(n); } );

  const int numReinit=10;
  for(int k=1; k<=numReinit; k++) {
    Ikat<NX,NY,NZ>::initialize<ENO2M, ENO2P>(F, 0.0, D, true);
    Ikat<NX,NY,NZ>::solve_eikonal<Upwind1M, Upwind1P>(F, 0.0, D);
    Ikat<NX,NY,NZ>::solve_eikonal<Upwind2M, Upwind2P>(F, 0.0, D);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { F(n)=D(n); } );
  }

  double V_tot;
  Yarn::ScalarFieldType VOF("VOF", NX,NY,NZ);
  Hedron<NX,NY,NZ> isosurf;
  VOF=isosurf.compute_volume(D,0.0);
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double& lsum) {
    lsum+=VOF(n);
  }, V_tot);
  V_tot=boost::mpi::all_reduce(globalcomm, V_tot, std::plus<double>());

  double Area=V_tot/param.getfloat("delz");
  double Area_err=std::fabs(Area-Ai)/Ai;
  if(globalcomm.rank()==0) printf("Relative error in Area = % 6e\n",Area_err);
  if( Area_err<0.1 ) return (0);
  return(1);
}

