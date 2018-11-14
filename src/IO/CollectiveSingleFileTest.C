#include <stdio.h>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>
#include "init/Ellipsoid.h"
#include "FDM/Yarn.h"
#include "FDM/Greige.h"
#include "GlobalVariables.h"
#include "IO/CollectiveSingleFile.h"

namespace pt = boost::property_tree;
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

  if(globalcomm.rank()==0) {
  std::stringstream strbuf;

  pt::ptree TopoNode;
  strbuf.str("");
  strbuf<<NZ*pz<<' '<<NY*py<<' '<<NX*px;
  TopoNode.put("<xmlattr>.TopologyType","3DCORECTMesh");
  TopoNode.put("<xmlattr>.Dimensions",strbuf.str());

  pt::ptree OriginNode;
  OriginNode.put("<xmlattr>.Name", "Origin");
  OriginNode.put("<xmlattr>.Dimensions", "3");
  strbuf.str("");
  strbuf<<grid.x(0)<<' '<<grid.y(0)<<' '<<grid.z(0);
  OriginNode.put_value(strbuf.str());

  pt::ptree SpacingNode=OriginNode;
  SpacingNode.put("<xmlattr>.Name", "Spacing");
  strbuf.str("");
  strbuf<<1.0<<' '<<1.0<<' '<<1.0;
  SpacingNode.put_value(strbuf.str());

  pt::ptree GeomNode;
  GeomNode.put("<xmlattr>.GeometryType", "ORIGIN_DXDYDZ");
  GeomNode.add_child("DataItem", OriginNode);
  GeomNode.add_child("DataItem", SpacingNode);

  pt::ptree GridNode;
  GridNode.put("<xmlattr>.Name","Ellipsoid");
  GridNode.add_child("Topology", TopoNode);
  GridNode.add_child("Geometry", GeomNode);

  pt::ptree BrickFileNode;
  BrickFileNode.put("<xmlattr>.Format", "Binary");
  BrickFileNode.put("<xmlattr>.Precision", "8");
  strbuf.str("");
  strbuf<<NZ*pz<<' '<<NY*py<<' '<<NX*px;
  BrickFileNode.put("<xmlattr>.Dimensions",strbuf.str());
  BrickFileNode.put_value("EllipsoidF.dat");

  pt::ptree AttributeNode;

  AttributeNode.put("<xmlattr>.Name", "F");
  BrickFileNode.put_value("EllipsoidF.dat");
  AttributeNode.put_child("DataItem", BrickFileNode);
  GridNode.add_child("Attribute", AttributeNode);

  AttributeNode.put("<xmlattr>.Name", "G");
  BrickFileNode.put_value("EllipsoidG.dat");
  AttributeNode.put_child("DataItem", BrickFileNode);
  GridNode.add_child("Attribute", AttributeNode);

  pt::ptree JoinFunctNode;
  JoinFunctNode.put("<xmlattr>.ItemType", "Function");
  strbuf.str("");
  strbuf<<NZ*pz<<' '<<NY*py<<' '<<NX*px<<' '<< 3;
  JoinFunctNode.put("<xmlattr>.Dimensions",strbuf.str());
  JoinFunctNode.put("<xmlattr>.Function", "JOIN($0, $1, $2)");

  AttributeNode.put("<xmlattr>.Name", "V");
  AttributeNode.put("<xmlattr>.AttributeType", "Vector");
  BrickFileNode.put_value("EllipsoidV.dat");
  strbuf.str("");
  strbuf<<NZ*pz*      NY*py*      NX*px*       0*8;
  BrickFileNode.put("<xmlattr>.Seek",strbuf.str());
  JoinFunctNode.put_child("DataItem", BrickFileNode);
  strbuf.str("");
  strbuf<<NZ*pz*      NY*py*      NX*px*       1*8;
  BrickFileNode.put("<xmlattr>.Seek",strbuf.str());
  JoinFunctNode.add_child("DataItem", BrickFileNode);
  strbuf.str("");
  strbuf<<NZ*pz*      NY*py*      NX*px*       2*8;
  BrickFileNode.put("<xmlattr>.Seek",strbuf.str());
  JoinFunctNode.add_child("DataItem", BrickFileNode);
  AttributeNode.put_child("DataItem", JoinFunctNode);
  GridNode.add_child("Attribute", AttributeNode);

  pt::ptree DomainNode;
  DomainNode.add_child("Grid", GridNode);

  pt::ptree XdmfNode;
  XdmfNode.add_child("Domain", DomainNode);

  pt::ptree tree;
  tree.add_child("Xdmf", XdmfNode);

  pt::xml_writer_settings<std::string> settings(' ', 2);
  write_xml("../data/Ellipsoid.xdmf", tree, std::locale(), settings);
  }
  }

  return(0);
}
