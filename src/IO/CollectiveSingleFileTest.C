#include <stdio.h>
#include "init/Ellipsoid.h"
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "GlobalVariables.h"
#include "IO/CollectiveSingleFile.h"

RunParams param;
boost::mpi::communicator globalcomm;
Corduroy cartcomm;
Greige grid;

int main(int argc, char *argv[]){
  boost::mpi::environment env(argc, argv);
  Kokkos::initialize();

  {
  int NX=72, NY=48, NZ=28;
  int px=1 , py=2 , pz=3 ;

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));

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

  CollectiveWriteScalartoSingleFile("../data/EllipsoidF.dat", NX, NY, NZ, F);

  {
  FILE * bovfile = fopen("../data/EllipsoidF.bov", "w");
  fprintf(bovfile, "DATA_FILE: EllipsoidF.dat\n"); 
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: F\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n",
                      grid.x(0),                 grid.y(0),                 grid.z(0));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n",
      grid.x(NX*px-1)-grid.x(0), grid.y(NY*py-1)-grid.y(0), grid.z(NZ*pz-1)-grid.z(0));
  fclose(bovfile);
  }

  Yarn::VectorFieldType V("V", NP, 3);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) {
    V(n,0)=F(n)*1.0;
    V(n,1)=F(n)*2.0;
    V(n,2)=F(n)*3.0;
  } );

  CollectiveWriteVectortoSingleFile("../data/EllipsoidV.dat", NX, NY, NZ, 3, V);
  {
  FILE * bovfile = fopen("../data/EllipsoidV.bov", "w");
  fprintf(bovfile, "DATA_FILE: EllipsoidV.dat\n");
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: V\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n", grid.x(0    ),  grid.y(0    ),  grid.z(0    ));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n", grid.x(NX*px),  grid.y(NY*py),  grid.z(NZ*pz));
  fprintf(bovfile, "#BYTE_OFFSET: %zu\n",   NP*px*py*pz*8);
  fprintf(bovfile, "#BYTE_OFFSET: %zu\n", 2*NP*px*py*pz*8);
  fclose(bovfile);
  }
  }


  {
  int NX=24, NY=48, NZ=84;
  int px=3 , py=2 , pz=1 ;

  param.set("px", std::to_string(px));
  param.set("py", std::to_string(py));
  param.set("pz", std::to_string(pz));

  size_t NP=NX*NY*NZ;
  cartcomm=Corduroy(globalcomm, px, py, pz);

  if(globalcomm.rank()==0){
    std::cout << "Initialized MPI with " << globalcomm.size() << " ranks\n";
    std::cout << "Partitioned to cartesian topology  (" << px << "," << py << "," << pz << ")\n"; 
    std::cout << "Per MPI problem size ("               << NX << "," << NY << "," << NZ << ")\n";
  };

  Yarn::ScalarFieldType F("F", NP);

  CollectiveReadScalarfromSingleFile("../data/EllipsoidF.dat", NX, NY, NZ, F);
  CollectiveWriteScalartoSingleFile ("../data/EllipsoidG.dat", NX, NY, NZ, F);

  FILE * bovfile = fopen("../data/EllipsoidG.bov", "w");
  fprintf(bovfile, "DATA_FILE: EllipsoidG.dat\n"); 
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: G\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+5.1f %+5.1f %+5.1f\n", grid.x(0    ),  grid.y(0    ),  grid.z(0    ));
  fprintf(bovfile, "BRICK_SIZE:   %+5.1f %+5.1f %+5.1f\n", grid.x(NX*px),  grid.y(NY*py),  grid.z(NZ*pz));
  fclose(bovfile);
  }
  Kokkos::finalize();
  return(0);
}
