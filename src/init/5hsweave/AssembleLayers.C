#include <stdio.h>
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Gossamer.h"
#include "IO/CollectiveSingleFile.h"
#include "GlobalVariables.h"
#include "analysis/Tricot.h"

const int NX=1800, NY=240, NZ=240;
const int MX=120;
const size_t NP=NX*NY*NZ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::ScopeGuard KokkosScopeGuard;

  param.set("periodic_x", "false");
  param.set("periodic_y", "true" );
  param.set("periodic_z", "true" );

  int px, py, pz;
  px=1;
  py=10;
  pz=10;
  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));

  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(0.0, 0.0, 0.0, 1.0/96, 1.0/96, 1.0/96);

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  double *Da=new double[NX*NY*NZ];
  double *Di=new double[MX*NY*NZ];
  Pique<double> Dq(Da, NX, NY, NZ);
  Pique<double> Dr(Di, MX, NY, NZ);

  for(size_t n=0; n<NX*NY*NZ; n++){
    Da[n]=1e30;
  }

  for(int m=0; m<10; m++) {
    char filename[100];
    sprintf(filename, "Layer%02d.dat", m);
    if(globalcomm.rank()==0) printf("%s\n", filename);
    CollectiveArraytoSingleFile ('r', filename, MX, NY, NZ, 1, Di);
    int is=NX/2-96/2-(4-m)*96-MX/2;
    for(int k=0; k<NZ; k++) {
      for(int j=0; j<NY; j++) {
        for(int i=0; i<MX; i++) {
          Dq(is+i,j,k)=std::min(Dq(is+i,j,k), Dr(i,j,k));
        }
      }
    }
  }


  CollectiveArraytoSingleFile ('w', "AssembledLayers.dat", NX, NY, NZ, 1, Da);

  Yarn::ScalarFieldType F("F", NP);
  Yarn::FortranArrayToScalarField (NP,     Da, F);
  Tricot<NX, NY, NZ> isosurf(F, 0.0);
  isosurf.write_silo("TricotAssembledLayers");

  return(0);
}

