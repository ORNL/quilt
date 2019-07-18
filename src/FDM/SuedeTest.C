#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "GlobalVariables.h"
#include "Utils.h"
#include "FDM/Ikat.h"
#include "FDM/Suede.h"
#include "FDM/Lendl.h"
#include "init/OneCylinder.h"

const int NX=80, NY=80, NZ=1;
const size_t NP = NX*NY*NZ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;
 
  // Set params 
  param.set("px","2");
  param.set("py","2");
  param.set("pz","1");
  param.set("delx","0.025");
  param.set("dely","0.025");
  param.set("delz","0.025");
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

  // Analytical distance and T
  Yarn::ScalarFieldType F     ("F"     , NP    );
  Yarn::ScalarFieldType T     ("T"     , NP    );
  Yarn::ScalarFieldType TA    ("TA"    , NP    );
  Kokkos::View<bool *>  B     ("B"     , NP    );
  Yarn::ScalarFieldType E     ("E"     , NP    );
  Yarn::VectorFieldType N     ("N"     , NP, 3 );
  double err;

  // Init "F"
  {
    const double pi = 4.0*atan(1.0);
    initOneCylinder(NP,NX,NY,NZ,F,0.49786);
    Ikat<NX,NY,NZ>::mark_bounding_nodes(F,0.0,B);
    Lendl<NX,NY,NZ>::normal(F,N);
    Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
      double theta = atan2(N(n,1),N(n,0));
      if(B(n)) T(n)=sin(theta);
      TA(n)=sin(theta);
    } );
  }
  Suede<NX,NY,NZ>::propagate(F,T);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
    if(std::fabs(F(n))<10.0*delx) {
      E(n)=std::fabs(T(n)-TA(n));
    }
    else E(n)=0.0;
  } );
  Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA(const size_t n, double &lmax) {
    lmax = std::fmax(lmax, E(n));
  }, Kokkos::Max<double>(err) );
  boost::mpi::all_reduce(globalcomm, err, boost::mpi::maximum<double>());
  if(globalcomm.rank()==0) printf("Err: % 6e\n", err);
  if(err>0.1) return(1);
  /* ------------------------------------------------------------------------ */

  return(0);
}

