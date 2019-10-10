#include <chrono>
#include "boost/mpi.hpp"
#include "boost/mpi/collectives.hpp"
#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "Utils.h"
#include "IO/CollectiveSingleFile.h"
#include "analysis/Hedron.h"
#include "FDM/Legrandite.h"
#include "init/OneCylinder.h"

typedef Yarn::ScalarFieldType ScalarFieldType;
typedef Yarn::VectorFieldType VectorFieldType;

const int NX=20, NY=NX, NZ=1, NF=8, NH=1;
size_t NP=NX*NY*NZ;
size_t NL=NP*NF*NF;

Corduroy cartcomm;
RunParams param;
boost::mpi::communicator globalcomm;
Greige grid;

/* ---------------------------------------------------------------------- */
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

  double h = param.getfloat("delx");
  param.set("delx",std::to_string(h/NF));
  param.set("dely",std::to_string(h/NF));
  param.set("delz",std::to_string(h/NF));

  int px=param.getint("px");
  int py=param.getint("py");
  int pz=param.getint("pz");
  cartcomm=Corduroy(globalcomm, px, py, pz);

  float delx=param.getfloat("delx");
  float dely=param.getfloat("dely");
  float delz=param.getfloat("delz");
  grid=Greige(-0.5*delx*NF*NX*px, -0.5*dely*NF*NY*py, -0.5*delz*NF*NZ*pz, delx, dely, delz);

// -------------- Begin initialization ---------------------------------------
  ScalarFieldType VOF("VOF", NP*NF*NF);
  ScalarFieldType F("F", NP);
  ScalarFieldType D("D", NL);

  {
    grid=Greige(-0.5*h*NX*px, -0.5*h*NY*py, -0.5*h*NZ*pz, h,h,h);
    initOneCylinder(NP,NX,NY,NZ,F,0.49786);
  }

  if(globalcomm.rank()==0) printf("Actual area is 0.77869\n");
  //CollectiveReadScalarfromSingleFile(datafile, NX, NY, NZ, F);
  VectorFieldType L("L",NL,3);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
    int i,j,k;
    TUP::tie(i,j,k)=Inego<NX,NY,NZ>(n);
    for(int ii=0; ii<NF; ii++) {
      for(int jj=0; jj<NF; jj++) {
        for(int kk=0; kk<1 ; kk++) {
          int nf=Inego<NX*NF,NY*NF,NZ>(i*NF+ii,j*NF+jj,k*NF+kk);
          L(nf,0)=i+(double)ii/NF;
          L(nf,1)=j+(double)jj/NF;
          L(nf,2)=k+(double)kk/NF;
        }
      }
    }
  } );
  ScalarFieldType FG("FG",(NX+1+2*NH)*(NY+1+2*NH)*(NZ+1+2*NH));
  Gossamer<double,NX,NY,NZ,NH,1+NH,NH,1+NH,NH,1+NH>::fill_ghost(F,FG);
  Legrandite<NX,NY,NZ,NH>::interpolate(NL,FG,L,D);
  double V_tot;
  Hedron<NX*NF,NY*NF,NZ> isosurf_fine_mesh;
  VOF=isosurf_fine_mesh.compute_volume(D,0.0);
  Kokkos::parallel_reduce(NP*NF*NF, KOKKOS_LAMBDA(const size_t n, double& lsum) {
    lsum+=VOF(n);
  }, V_tot);
  V_tot=boost::mpi::all_reduce(globalcomm, V_tot, std::plus<double>());
  if(globalcomm.rank()==0) printf("Hedron Area = % 6e\n",V_tot/param.getfloat("delz"));
}

