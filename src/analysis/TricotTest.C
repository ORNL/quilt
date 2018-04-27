#include <stdio.h>
#include "init/Ellipsoid.h"
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "FDM/Gossamer.h"
#include "IO/CollectiveSingleFile.h"
#include "GlobalVariables.h"
#include "Tricot.h"

const int NX=24, NY=16, NZ=14;
const int px=3 , py=3 , pz=2 ;

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::initialize();

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));
  param.set("periodic_x", "false");
  param.set("periodic_y", "false");
  param.set("periodic_z", "false");

  size_t NP=NX*NY*NZ;
  cartcomm=Corduroy(globalcomm, px, py, pz);
  grid=Greige(-0.5*(NX*px-1), -0.5*(NY*py-1), -0.5*(NZ*pz-1), 1.0, 1.0, 1.0);//Reinitialize for a 0,0,0 centered mesh

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n";
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  Yarn::ScalarFieldType F("F", NP);
  initEllipsoid(NP, NX, NY, NZ, F);

  CollectiveWriteScalartoSingleFile("tricotF.dat", NX, NY, NZ, F);
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("tricotF.bov", NX, NY, NZ, "tricotF.dat", "F");

  Tricot<NX, NY, NZ> isosurf(F, 200.0);

  isosurf.InterpolateVariable("F", F);
  Yarn::ScalarFieldType G("G", NP);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t &n) { G(n)=F(n)+50.0;} );
  isosurf.InterpolateVariable("G", G);
  isosurf.write_silo();

  Kokkos::finalize();
  return(0);
}

