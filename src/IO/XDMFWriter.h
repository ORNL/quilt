#ifndef XDMFWRITER_H
#define XDMFWRITER_H

#include <iostream>
#include <fstream>
#include "FDM/Yarn.h"
#include "RunParams.h"

namespace pt = boost::property_tree;
class XDMFWriter {
   public:
    std::stringstream strbuf;
    pt::ptree TopoNode;
    pt::ptree OriginNode;
    pt::ptree SpacingNode;
    pt::ptree GeomNode;
    pt::ptree GridNode;
    pt::ptree BrickFileNode;
    pt::ptree AttributeNode;
    pt::ptree DomainNode;
    pt::ptree XdmfNode;
    pt::ptree tree;

    std::stringstream vecdimbuf, uoffsetbuf, voffsetbuf, woffsetbuf;

    // Constructor
    XDMFWriter(void) {}
    XDMFWriter(std::string GridName,                    // Grid name
               double nx, double ny, double nz,         // Size
               double ox, double oy, double oz,         // Origin
               double dx, double dy, double dz ) {      // Spacing
      add_grid(GridName);
      add_topology(nx,ny,nz);
      add_geometry(ox,oy,oz, dx,dy,dz);
    }

    // Destructor
    ~XDMFWriter(void) {}

    void add_grid(std::string GridName) { if(globalcomm.rank()==0) {
      GridNode.put("<xmlattr>.Name",GridName.c_str());
    } }

    void add_topology(int NXpx, int NYpy, int NZpz) { if(globalcomm.rank()==0) {
      strbuf.str("");
      strbuf<<NZpz<<' '<<NYpy<<' '<<NXpx;
      TopoNode.put("<xmlattr>.TopologyType","3DCORECTMesh");
      TopoNode.put("<xmlattr>.Dimensions", strbuf.str());
      GridNode.add_child("Topology", TopoNode);

      BrickFileNode.put("<xmlattr>.Format", "Binary");
      BrickFileNode.put("<xmlattr>.Precision", "8");
      strbuf.str("");
      strbuf<<NZpz<<' '<<NYpy<<' '<<NXpx;
      BrickFileNode.put("<xmlattr>.Dimensions",strbuf.str());

      vecdimbuf.str("");
      vecdimbuf<<NZpz<<' '<<NYpy<<' '<<NXpx<<' '<<3;
      uoffsetbuf.str("");
      uoffsetbuf<<NXpx*NYpy*NZpz*8*0;
      voffsetbuf.str("");
      voffsetbuf<<NXpx*NYpy*NZpz*8*1;
      woffsetbuf.str("");
      woffsetbuf<<NXpx*NYpy*NZpz*8*2;
    } }

    void add_geometry(double ox, double oy, double oz, double delx, double dely, double delz) { if(globalcomm.rank()==0) {
      OriginNode.put("<xmlattr>.Name", "Origin");
      OriginNode.put("<xmlattr>.Dimensions", "3");
      strbuf.str("");
      strbuf<<ox<<' '<<oy<<' '<<oz;
      OriginNode.put_value(strbuf.str());
     
      SpacingNode.put("<xmlattr>.Name", "Spacing");
      SpacingNode.put("<xmlattr>.Dimensions", "3");
      strbuf.str("");
      strbuf<<delx<<' '<<dely<<' '<<delz;
      SpacingNode.put_value(strbuf.str());

      GeomNode.put("<xmlattr>.GeometryType", "ORIGIN_DXDYDZ");
      GeomNode.add_child("DataItem", OriginNode);
      GeomNode.add_child("DataItem", SpacingNode);

      GridNode.add_child("Geometry", GeomNode);
    } }

    void add_scalar(std::string var_name, std::string file_name) { if(globalcomm.rank()==0) {
      AttributeNode.put("<xmlattr>.Name", var_name.c_str());
      BrickFileNode.put_value(file_name.c_str());
      AttributeNode.put_child("DataItem", BrickFileNode);
      GridNode.add_child("Attribute", AttributeNode);
    } }

    void add_vector(std::string var_name, std::string file_name) { if(globalcomm.rank()==0) {
      pt::ptree JoinFunctNode;
      JoinFunctNode.put("<xmlattr>.ItemType", "Function");
      JoinFunctNode.put("<xmlattr>.Dimensions",vecdimbuf.str());
      JoinFunctNode.put("<xmlattr>.Function", "JOIN($0, $1, $2)");
      AttributeNode.put("<xmlattr>.Name", var_name.c_str());
      AttributeNode.put("<xmlattr>.AttributeType", "Vector");
      BrickFileNode.put_value(file_name.c_str());
      BrickFileNode.put("<xmlattr>.Seek", uoffsetbuf.str());
      JoinFunctNode.put_child("DataItem", BrickFileNode);
      BrickFileNode.put("<xmlattr>.Seek", voffsetbuf.str());
      JoinFunctNode.add_child("DataItem", BrickFileNode);
      BrickFileNode.put("<xmlattr>.Seek", woffsetbuf.str());
      JoinFunctNode.add_child("DataItem", BrickFileNode);
      AttributeNode.put_child("DataItem", JoinFunctNode);
      GridNode.add_child("Attribute", AttributeNode);
    } }

    void write_xdmf_file(std::string file_name) { if(globalcomm.rank()==0) {
      DomainNode.add_child("Grid", GridNode);
      XdmfNode.add_child("Domain", DomainNode);
      tree.add_child("Xdmf", XdmfNode);
      pt::xml_writer_settings<std::string> settings(' ', 2);
      write_xml(file_name.c_str(), tree, std::locale(), settings);
    } }
};

#endif

