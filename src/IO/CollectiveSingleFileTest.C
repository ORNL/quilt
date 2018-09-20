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
  Kokkos::ScopeGuard KokkosScopeGuard;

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
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile("../data/EllipsoidF.bov", NX, NY, NZ, "EllipsoidF.dat", "F");

  Yarn::VectorFieldType V("V", NP, 3);
  Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) {
    V(n,0)=F(n)*1.0;
    V(n,1)=F(n)*2.0;
    V(n,2)=F(n)*3.0;
  } );

  CollectiveWriteVectortoSingleFile("../data/EllipsoidV.dat", NX, NY, NZ, 3, V);
  if(globalcomm.rank()==0) {
  FILE * bovfile = fopen("../data/EllipsoidV.bov", "w");
  fprintf(bovfile, "DATA_FILE: EllipsoidV.dat\n");
  fprintf(bovfile, "DATA_SIZE: %4d %4d %4d\n", NX*px, NY*py, NZ*pz);
  fprintf(bovfile, "DATA_FORMAT: DOUBLE\n");
  fprintf(bovfile, "VARIABLE: V\n");
  fprintf(bovfile, "BRICK_ORIGIN: %+12.7e %+12.7e %+12.7e\n", grid.x(0    ),  grid.y(0    ),  grid.z(0    ));
  fprintf(bovfile, "BRICK_SIZE:   %+12.7e %+12.7e %+12.7e\n",
      grid.x(NX*px-1)-grid.x(0),
      grid.y(NY*py-1)-grid.y(0),
      grid.z(NZ*pz-1)-grid.z(0) );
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
  if(globalcomm.rank()==0)
      WriteBOVforScalarinSingleFile ("../data/EllipsoidG.bov", NX, NY, NZ, "EllipsoidG.dat", "G");
  }

const char *xdmf_format= R"GJLX(
<Xdmf Version="2.2">
  <Domain>
      <Grid Name="Grow" GridType="Uniform">
      <Topology TopologyType="3DCORECTMesh" Dimensions=" 84  96  72"/>
      <Geometry GeometryType="ORIGIN_DXDYDZ">
        <DataItem Name="Origin" Dimensions="3" NumberType="Float" Precision="4" Format="XML">
                        -35.5 -47.5 -41.5
        </DataItem>
        <DataItem Name="Spacing" Dimensions="3" NumberType="Float" Precision="4" Format="XML">
                        +1.0 +1.0 +1.0
        </DataItem>
      </Geometry>
      <Attribute Name="F" AttributeType="Scalar" Center="Node">
        <DataItem Format="Binary" NumberType="Float" Precision="8" Dimensions=" 84  96  72">EllipsoidF.dat</DataItem>
      </Attribute>
      <Attribute Name="G" AttributeType="Scalar" Center="Node">
        <DataItem Format="Binary" NumberType="Float" Precision="8" Dimensions=" 84  96  72">EllipsoidG.dat</DataItem>
      </Attribute>
      <Attribute Name="V" AttributeType="Vector" Center="Node">
        <DataItem Format="Binary" NumberType="Float" Precision="8" Dimensions=" 84  96  72">EllipsoidV.dat</DataItem>
      </Attribute>
    </Grid>
  </Domain>
</Xdmf>
)GJLX";

  if(globalcomm.rank()==0) {
  FILE * bovfile = fopen("../data/Ellipsoid.xdmf", "w");
  fprintf(bovfile, xdmf_format);
  fclose(bovfile);
  }

  return(0);
}
