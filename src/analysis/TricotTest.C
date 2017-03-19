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
  {
  FILE * bovfile = fopen("tricotF.bov", "w");
  fprintf(bovfile, "DATA_FILE: tricotF.dat\n");
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: F\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n",
                      grid.x(0),                 grid.y(0),                 grid.z(0));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n",
      grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
  fclose(bovfile);
  }

  size_t NG=(NX+1)*(NY+1)*(NZ+1);
  Yarn::ScalarFieldType G("G", NG);
  Gossamer<double, NX, NY, NZ, 0, 1, 0, 1, 0, 1>::fill_ghost(F, G);

  int MX=NX+1, MY=NY+1, MZ=NZ+1;
  if(cartcomm.x.rank()==px-1) MX=NX;
  if(cartcomm.y.rank()==py-1) MY=NY;
  if(cartcomm.z.rank()==pz-1) MZ=NZ;
  Tricot<NX, NY, NZ> isosurf;
  isosurf.Triangulate(G, 200.0, MX, MY, MZ);
  isosurf.write_silo();

  Kokkos::finalize();
  return(0);
}

