#ifndef TRICOT_H
#define TRICOT_H

#include <assert.h>
#include <silo.h>
#include <boost/filesystem.hpp>
#include "FDM/Yarn.h"
#include "FDM/Inego.h"
#include "FDM/Gossamer.h"
#include "GlobalVariables.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// Templated on N[XYZ] for consistency.
// However, the field variable should be provided +1 in all dimensions.
// So use a K[XYZ] which equals N[XYZ]+1 to sweep the field variable
template <size_t NX, size_t NY, size_t NZ>
class Tricot {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Kokkos::View<int    *> IndexType;
    typedef Kokkos::View<double *> RatioType;

    static const int KX=NX+1;
    static const int KY=NY+1;
    static const int KZ=NZ+1;
    size_t const NG=KX*KY*KZ;

    int num_vertices;
    int num_triangles;
    IndexType vert_iloc, vert_jloc, vert_kloc, vert_dirn;
    RatioType vert_rato;
    IndexType trngl;
    IndexType trngl_iloc, trngl_jloc, trngl_kloc;
    RatioType trngl_area;

    static const int XEDGE=1, YEDGE=2, ZEDGE=3;

  public:
    typedef Kokkos::View<double *> ScalarVertexType;
    std::map<std::string, ScalarVertexType> ScalarVertexVariables;

  public:
    Tricot() : num_vertices(0), num_triangles(0) {}
    /* ---------------------------------------------------------------------- */
    Tricot(ScalarFieldType FI, double isolevel) : num_vertices(0), num_triangles(0) {
      Triangulate(FI, isolevel);
      ComputeArea();
    }
    /* ---------------------------------------------------------------------- */
    void Triangulate(ScalarFieldType FI, double isolevel) {
      assert(FI.dimension_0()==NX*NY*NZ);

      size_t NG=(NX+1)*(NY+1)*(NZ+1);
      Yarn::ScalarFieldType F("F", NG);
      Gossamer<double, NX, NY, NZ, 0, 1, 0, 1, 0, 1>::fill_ghost(FI, F);

      int MX=NX+1, MY=NY+1, MZ=NZ+1;
      if(!param.getbool("periodic_x") && cartcomm.x.rank()==cartcomm.x.size()-1) MX=NX;
      if(!param.getbool("periodic_y") && cartcomm.y.rank()==cartcomm.y.size()-1) MY=NY;
      if(!param.getbool("periodic_z") && cartcomm.z.rank()==cartcomm.z.size()-1) MZ=NZ;
      assert(MX<=KX && MY<=KY && MZ<=KZ);

      std::vector<int> tT=triTable();
      IndexType triTable("triTable", 256*16);
      IndexType triCount("triCount", 256   );
      IndexType::HostMirror triTableHost=Kokkos::create_mirror_view(triTable);
      IndexType::HostMirror triCountHost=Kokkos::create_mirror_view(triCount);
      for(int i=0; i<256; i++){
        for(int m=0; m<16; m++){
          triTableHost(i*16+m)=tT.at(i*16+m);
          if(tT.at(i*16+m)==-1) {
            triCountHost(i)=m/3;
            break;
          }
        }
      }
      Kokkos::deep_copy(triTable, triTableHost);
      Kokkos::deep_copy(triCount, triCountHost);

      int num_xvert, num_yvert, num_zvert;
      IndexType xEdg("xEdg", NG);
      IndexType yEdg("yEdg", NG);
      IndexType zEdg("zEdg", NG);
      IndexType tSwp("tSwp", NG);
      IndexType nCub("nCub", NG);
      IndexType nTrg("nTrg", NG);

      Kokkos::parallel_for(NG, KOKKOS_LAMBDA(const size_t& n) {
          xEdg(n)=yEdg(n)=zEdg(n)=0;
          int      i,j,k;
          TUP::tie(i,j,k) = Inego<KX,KY,KZ>(n);
          if( i<MX-1) {
            size_t n1     = Inego<KX,KY,KZ>(i+1, j  , k  );
            if( (F(n)<isolevel) != (F(n1)<isolevel) ) xEdg(n)=1;
          }
          if( j<MY-1) {
            size_t n1     = Inego<KX,KY,KZ>(i  , j+1, k  );
            if( (F(n)<isolevel) != (F(n1)<isolevel) ) yEdg(n)=1;
          }
          if( k<MZ-1) {
            size_t n1     = Inego<KX,KY,KZ>(i  , j  , k+1);
            if( (F(n)<isolevel) != (F(n1)<isolevel) ) zEdg(n)=1;
          }
      } );

      num_vertices=0;
      Kokkos::parallel_reduce(NG, KOKKOS_LAMBDA(const size_t& n, int& lsum) { lsum+=xEdg(n); }, num_xvert);
      Kokkos::parallel_reduce(NG, KOKKOS_LAMBDA(const size_t& n, int& lsum) { lsum+=yEdg(n); }, num_yvert);
      Kokkos::parallel_reduce(NG, KOKKOS_LAMBDA(const size_t& n, int& lsum) { lsum+=zEdg(n); }, num_zvert);
      num_vertices=num_xvert+num_yvert+num_zvert;

      if(num_vertices==0) return;

      std::swap(tSwp, xEdg);
      Kokkos::parallel_scan(NG, KOKKOS_LAMBDA(const size_t& n, int& upd, const bool& final) {
          if(final) xEdg(n)=upd;
          upd+=tSwp(n);
      } );

      std::swap(tSwp, yEdg);
      Kokkos::parallel_scan(NG, KOKKOS_LAMBDA(const size_t& n, int& upd, const bool& final) {
          if(final) yEdg(n)=upd;
          upd+=tSwp(n);
      } );

      std::swap(tSwp, zEdg);
      Kokkos::parallel_scan(NG, KOKKOS_LAMBDA(const size_t& n, int& upd, const bool& final) {
          if(final) zEdg(n)=upd;
          upd+=tSwp(n);
      } );

      Kokkos::parallel_for(NG, KOKKOS_LAMBDA(const size_t& n) {
          yEdg(n)+=num_xvert;
          zEdg(n)+=num_xvert+num_yvert;
      } );

      IndexType locl_iloc=vert_iloc=IndexType("vert_iloc", num_vertices);
      IndexType locl_jloc=vert_jloc=IndexType("vert_jloc", num_vertices);
      IndexType locl_kloc=vert_kloc=IndexType("vert_kloc", num_vertices);
      IndexType locl_dirn=vert_dirn=IndexType("vert_dirn", num_vertices);
      RatioType locl_rato=vert_rato=RatioType("vert_rato", num_vertices);

      Kokkos::parallel_for(NG, KOKKOS_LAMBDA(const size_t& n) {
          int      i,j,k;
          TUP::tie(i,j,k) = Inego<KX,KY,KZ>(n);
          if( i<MX-1) {
            size_t n1     = Inego<KX,KY,KZ>(i+1, j  , k  );
            if( (F(n)<isolevel) != (F(n1)<isolevel) ) {
              int m=xEdg(n);
              locl_iloc(m)=i;
              locl_jloc(m)=j;
              locl_kloc(m)=k;
              locl_dirn(m)=XEDGE;
              locl_rato(m)=(F(n1)-isolevel)/(F(n1)-F(n));
            }
          }
          if( j<MY-1) {
            size_t n1     = Inego<KX,KY,KZ>(i  , j+1, k  );
            if( (F(n)<isolevel) != (F(n1)<isolevel) ) {
              int m=yEdg(n);
              locl_iloc(m)=i;
              locl_jloc(m)=j;
              locl_kloc(m)=k;
              locl_dirn(m)=YEDGE;
              locl_rato(m)=(F(n1)-isolevel)/(F(n1)-F(n));
            }
          }
          if( k<MZ-1) {
            size_t n1     = Inego<KX,KY,KZ>(i  , j  , k+1);
            if( (F(n)<isolevel) != (F(n1)<isolevel) ) {
              int m=zEdg(n);
              locl_iloc(m)=i;
              locl_jloc(m)=j;
              locl_kloc(m)=k;
              locl_dirn(m)=ZEDGE;
              locl_rato(m)=(F(n1)-isolevel)/(F(n1)-F(n));
            }
          }
          nTrg(n)=0;
          nCub(n)=0;
          if( i<MX-1 && j<MY-1 && k<MZ-1) {
            if (F(Inego<KX,KY,KZ>(i  , j  , k  )) < isolevel) nCub(n) |= 1;
            if (F(Inego<KX,KY,KZ>(i+1, j  , k  )) < isolevel) nCub(n) |= 2;
            if (F(Inego<KX,KY,KZ>(i+1, j+1, k  )) < isolevel) nCub(n) |= 4;
            if (F(Inego<KX,KY,KZ>(i  , j+1, k  )) < isolevel) nCub(n) |= 8;
            if (F(Inego<KX,KY,KZ>(i  , j  , k+1)) < isolevel) nCub(n) |= 16;
            if (F(Inego<KX,KY,KZ>(i+1, j  , k+1)) < isolevel) nCub(n) |= 32;
            if (F(Inego<KX,KY,KZ>(i+1, j+1, k+1)) < isolevel) nCub(n) |= 64;
            if (F(Inego<KX,KY,KZ>(i  , j+1, k+1)) < isolevel) nCub(n) |= 128;
            nTrg(n)=triCount(nCub(n));
          }
      } );

      Kokkos::parallel_reduce(NG, KOKKOS_LAMBDA(const size_t& n, int& lsum) { lsum+=nTrg(n); }, num_triangles);

      std::swap(tSwp, nTrg);
      Kokkos::parallel_scan(NG, KOKKOS_LAMBDA(const size_t& n, int& upd, const bool& final) {
          if(final) nTrg(n)=upd;
          upd+=tSwp(n);
      } );

      IndexType locl_trngl=trngl     =IndexType("trngl"     , num_triangles*3);
                locl_iloc =trngl_iloc=IndexType("trngl_iloc", num_triangles  );
                locl_jloc =trngl_jloc=IndexType("trngl_jloc", num_triangles  );
                locl_kloc =trngl_kloc=IndexType("trngl_kloc", num_triangles  );
      Kokkos::parallel_for(NG, KOKKOS_LAMBDA(const size_t& n) {
          int      i,j,k;
          TUP::tie(i,j,k) = Inego<KX,KY,KZ>(n);
          if( i<MX-1 && j<MY-1 && k<MZ-1) {
            int e[12] = {
              xEdg(Inego<KX,KY,KZ>(i  , j  , k  )), // 0
              yEdg(Inego<KX,KY,KZ>(i+1, j  , k  )), // 1
              xEdg(Inego<KX,KY,KZ>(i  , j+1, k  )), // 2
              yEdg(Inego<KX,KY,KZ>(i  , j  , k  )), // 3
              xEdg(Inego<KX,KY,KZ>(i  , j  , k+1)), // 4
              yEdg(Inego<KX,KY,KZ>(i+1, j  , k+1)), // 5
              xEdg(Inego<KX,KY,KZ>(i  , j+1, k+1)), // 6
              yEdg(Inego<KX,KY,KZ>(i  , j  , k+1)), // 7
              zEdg(Inego<KX,KY,KZ>(i  , j  , k  )), // 8
              zEdg(Inego<KX,KY,KZ>(i+1, j  , k  )), // 9
              zEdg(Inego<KX,KY,KZ>(i+1, j+1, k  )), //10
              zEdg(Inego<KX,KY,KZ>(i  , j+1, k  ))  //11
            };
            for(int m=0; m<3*triCount(nCub(n)); m++){
              locl_trngl(nTrg(n)*3+m)=e[triTable(nCub(n)*16+m)];
            }
            for(int m=0; m<  triCount(nCub(n)); m++){
              locl_iloc(nTrg(n)  +m)=i;
              locl_jloc(nTrg(n)  +m)=j;
              locl_kloc(nTrg(n)  +m)=k;
            }
          }
      } );
    }

    /* ---------------------------------------------------------------------- */
    void ComputeArea() {
      double delx=param.present("delx") ? param.getfloat("delx") : 1.0;
      double dely=param.present("dely") ? param.getfloat("dely") : 1.0;
      double delz=param.present("delz") ? param.getfloat("delz") : 1.0;
      trngl_area=RatioType("trngl_area", num_triangles);
      if(num_vertices==0) return;
      IndexType locl_trngl=trngl;
      IndexType locl_iloc=vert_iloc;
      IndexType locl_jloc=vert_jloc;
      IndexType locl_kloc=vert_kloc;
      IndexType locl_dirn=vert_dirn;
      RatioType locl_rato=vert_rato;
      RatioType locl_area=trngl_area;
      Kokkos::parallel_for(num_triangles, KOKKOS_LAMBDA(const size_t &n) {
        double xv[3], yv[3], zv[3];
        for(int m=0; m<3; m++) {
          int v=locl_trngl(n*3+m);
          xv[m]=locl_iloc(v);
          yv[m]=locl_jloc(v);
          zv[m]=locl_kloc(v);
          if(locl_dirn(v)==XEDGE) xv[m] += (1.0-locl_rato(v));
          if(locl_dirn(v)==YEDGE) yv[m] += (1.0-locl_rato(v));
          if(locl_dirn(v)==ZEDGE) zv[m] += (1.0-locl_rato(v));
        }

        double ax = (xv[1] - xv[0])*delx;
        double ay = (yv[1] - yv[0])*dely;
        double az = (zv[1] - zv[0])*delz;

        double bx = (xv[2] - xv[0])*delx;
        double by = (yv[2] - yv[0])*dely;
        double bz = (zv[2] - zv[0])*delz;

        double cx = ay*bz - az*by;
        double cy = az*bx - ax*bz;
        double cz = ax*by - ay*bx;

        locl_area(n) = sqrt(cx*cx+cy*cy+cz*cz)/2.0;
      } );
    }

    /* ---------------------------------------------------------------------- */
    void InsertVariable(std::string varname, ScalarFieldType FI) {
      assert(FI.dimension_0()==NX*NY*NZ);
      ScalarVertexType FV=InterpolateVariable(FI);
      ScalarVertexVariables.insert(std::make_pair(varname, FV));
    }

    /* ---------------------------------------------------------------------- */
    ScalarVertexType InterpolateVariable(ScalarFieldType FI) {
      assert(FI.dimension_0()==NX*NY*NZ);
      ScalarVertexType FV("FV", num_vertices);

      Yarn::ScalarFieldType FG("FG", NG);
      Gossamer<double, NX, NY, NZ, 0, 1, 0, 1, 0, 1>::fill_ghost(FI, FG);
      if(num_vertices==0) return FV;

      IndexType locl_iloc=vert_iloc;
      IndexType locl_jloc=vert_jloc;
      IndexType locl_kloc=vert_kloc;
      IndexType locl_dirn=vert_dirn;
      RatioType locl_rato=vert_rato;
      Kokkos::parallel_for(num_vertices, KOKKOS_LAMBDA(const size_t &n) {
        int i=locl_iloc(n);
        int j=locl_jloc(n);
        int k=locl_kloc(n);
        double r0=locl_rato(n);
        double r1=1.0-r0;
        size_t n0, n1;
                                n0 = Inego<KX,KY,KZ>(i  , j  , k  );
        if(locl_dirn(n)==XEDGE) n1 = Inego<KX,KY,KZ>(i+1, j  , k  );
        if(locl_dirn(n)==YEDGE) n1 = Inego<KX,KY,KZ>(i  , j+1, k  );
        if(locl_dirn(n)==ZEDGE) n1 = Inego<KX,KY,KZ>(i  , j  , k+1);
        FV(n) = ( r0*FG(n0) + r1*FG(n1) );
      } );
      return FV;
    }

    /* ---------------------------------------------------------------------- */
    ScalarFieldType ComputeSurfaceAverage() {
      ScalarFieldType FI("FI", NX*NY*NZ);
      Kokkos::parallel_for(NX*NY*NZ, KOKKOS_LAMBDA(const size_t &n) { FI(n)=1.0; } );
      return ComputeSurfaceAverage(FI);
    }

    /* ---------------------------------------------------------------------- */
    ScalarFieldType ComputeSurfaceAverage(ScalarFieldType FI) {
      ScalarVertexType FV=InterpolateVariable(FI);
      ScalarFieldType S("S", NX*NY*NZ);
      Kokkos::View<double *, Kokkos::MemoryTraits<Kokkos::Atomic>> S_a=S;
      IndexType locl_trngl=trngl;
      IndexType locl_iloc=trngl_iloc;
      IndexType locl_jloc=trngl_jloc;
      IndexType locl_kloc=trngl_kloc;
      RatioType locl_area=trngl_area;
      Kokkos::parallel_for(num_triangles, KOKKOS_LAMBDA(const size_t &n) {
        int i=locl_iloc(n);
        int j=locl_jloc(n);
        int k=locl_kloc(n);
        size_t n0 = Inego<NX,NY,NZ>(i, j, k);
        double f1=locl_area(n);
        S_a(n0)+=locl_area(n)*(FV(locl_trngl(n*3+0))+FV(locl_trngl(n*3+1))+FV(locl_trngl(n*3+2)))/3.0;
      } );
      return S;
    };

    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    void write_silo(std::string prefix="Tricot") const {
      if(globalcomm.rank()==0) {
        std::string dirname=prefix+"_silodir";
        if(!boost::filesystem::exists(dirname)) {
          boost::filesystem::path dir(dirname);
          boost::filesystem::create_directory(dir);
        }
      }
      globalcomm.barrier();

      std::vector<int> num_vg;
      gather(globalcomm, num_vertices, num_vg, 0);
      int rank=cartcomm.yz.rank();
      char filename[1000], dirname[1000], meshname[1000], zonename[1000];
      sprintf(filename, "%s_silodir/%s%06d.silo", prefix.c_str(), prefix.c_str(), cartcomm.x.rank());
      DBfile *file=nullptr;
      if(rank==0) file=DBCreate(filename, DB_CLOBBER, DB_LOCAL, NULL, DB_HDF5);
      for(int m=0; m<cartcomm.yz.size(); m++){
        if(rank!=0 && rank!=m) continue;
        if(rank!=0 && rank==m) {
          cartcomm.yz.send(0, 46, num_vertices);
          cartcomm.yz.send(0, 47, num_triangles);
          if(num_vertices==0) return;
          std::vector<double> xvVec, yvVec, zvVec;
          get_vertex_coordinates(xvVec, yvVec, zvVec);
          IndexType::HostMirror trHost=Kokkos::create_mirror_view(trngl);
          Kokkos::deep_copy(trHost, trngl);
          std::vector<int> trVec(trHost.ptr_on_device(), trHost.ptr_on_device()+3*num_triangles);
          cartcomm.yz.send(0, 48, xvVec);
          cartcomm.yz.send(0, 49, yvVec);
          cartcomm.yz.send(0, 50, zvVec);
          cartcomm.yz.send(0, 51, trVec);
          int varnum=0;
          for(auto it: ScalarVertexVariables) {
            varnum++;
            ScalarVertexType FV=it.second;
            ScalarVertexType::HostMirror FVHost = Kokkos::create_mirror_view(FV);
            Kokkos::deep_copy(FVHost, FV);
            std::vector<double> FVVec(FVHost.ptr_on_device(), FVHost.ptr_on_device()+num_vertices);
            cartcomm.yz.send(0, 70+varnum, FVVec);
          }
          return;
        }
        std::vector<double> xvVec, yvVec, zvVec;
        std::vector<int   > trVec;
        int num_v2, num_t2;
        if(m==0){
          if(num_vertices==0) continue;
          get_vertex_coordinates(xvVec, yvVec, zvVec);
          IndexType::HostMirror trHost=Kokkos::create_mirror_view(trngl);
          Kokkos::deep_copy(trHost, trngl);
          trVec=std::vector<int>(trHost.ptr_on_device(), trHost.ptr_on_device()+3*num_triangles);
          num_v2=num_vertices;
          num_t2=num_triangles;
        } else {
          cartcomm.yz.recv(m, 46, num_v2);
          cartcomm.yz.recv(m, 47, num_t2);
          if(num_v2==0) continue;
          cartcomm.yz.recv(m, 48, xvVec);
          cartcomm.yz.recv(m, 49, yvVec);
          cartcomm.yz.recv(m, 50, zvVec);
          cartcomm.yz.recv(m, 51, trVec);
        }
        double* coords[3]={xvVec.data(), yvVec.data(), zvVec.data()};
        sprintf( dirname, "TricotMesh%06d", m);
        DBMkDir (file, dirname);
        DBSetDir(file, dirname);
        sprintf(meshname, "TricotMesh%06d", m);
        sprintf(zonename, "TricotZone%06d", m);
        DBPutUcdmesh(file, meshname, 3, NULL, coords, num_v2, num_t2, zonename, NULL, DB_DOUBLE, NULL);
        DBPutZonelist2(file, zonename, num_t2, 3, trVec.data(), 3*num_t2, 0, 0, 0,
                (std::vector<int>{DB_ZONETYPE_TRIANGLE}).data(),
                (std::vector<int>{3}).data(), (std::vector<int>{num_t2}).data(), 1, NULL);

        int varnum=0;
        for(auto it: ScalarVertexVariables) {
          varnum++;
          std::vector<double> FVVec;
          if(m==0){
            ScalarVertexType FV=it.second;
            ScalarVertexType::HostMirror FVHost = Kokkos::create_mirror_view(FV);
            Kokkos::deep_copy(FVHost, FV);
            FVVec=std::vector<double>(FVHost.ptr_on_device(), FVHost.ptr_on_device()+num_vertices);
          } else {
            cartcomm.yz.recv(m, 70+varnum, FVVec);
          }
          DBPutUcdvar1(file, it.first.c_str(), meshname, FVVec.data(), num_v2, NULL, 0, DB_DOUBLE, DB_NODECENT, NULL);
        }
        DBSetDir(file, "/");
      }
      if(rank==0) DBClose(file);
      if(globalcomm.rank()==0) {
        std::vector<std::string> pathnames;
        std::vector<std::string> meshnames;
        std::vector<char*> meshnamesptr;
        std::vector<int> meshtypes;
        std::vector<int> vartypes;
        for(int n=0; n<globalcomm.size(); n++) {
          if(num_vg.at(n)!=0) {
            char name[1000];
            sprintf(filename, "%s_silodir/%s%06d.silo", prefix.c_str(), prefix.c_str(), n%cartcomm.x.size());
            sprintf( dirname,"TricotMesh%06d", n/cartcomm.x.size());
            sprintf(meshname,"TricotMesh%06d", n/cartcomm.x.size());
            sprintf(name,"%s:%s/%s", filename,  dirname, meshname);
            meshnames.push_back(std::string(name));
            meshnamesptr.push_back((char*)meshnames.back().c_str());
            meshtypes.push_back(DB_UCDMESH);
            sprintf(name, "%s:%s", filename,  dirname);
            pathnames.push_back(std::string(name));
            vartypes.push_back(DB_UCDVAR);
          }
        }
        file=DBCreate(std::string(prefix+".silo").c_str(), DB_CLOBBER, DB_LOCAL, NULL, DB_HDF5);
        DBPutMultimesh(file, "TricotMesh", meshnamesptr.size(), meshnamesptr.data(), meshtypes.data(), NULL);

        auto writemultivar = [=](std::string varname) {
          std::vector<std::string> varnames;
          std::vector<char*> varnamesptr;
          for(auto str: pathnames) {
            varnames.push_back(str+"/"+varname);
            varnamesptr.push_back((char*)varnames.back().c_str());
          }
          DBPutMultivar (file, varname.c_str(), varnamesptr.size(), varnamesptr.data(), vartypes.data(), NULL);
        };

        for(auto it: ScalarVertexVariables) writemultivar(it.first);
        DBClose(file);
      }
      return;
    }

  private:
    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    void get_vertex_coordinates(std::vector<double> &xvVec,
                                std::vector<double> &yvVec,
                                std::vector<double> &zvVec) const {
      xvVec.resize(num_vertices);
      yvVec.resize(num_vertices);
      zvVec.resize(num_vertices);

      IndexType::HostMirror vert_ilocHost =Kokkos::create_mirror_view(vert_iloc);
      IndexType::HostMirror vert_jlocHost =Kokkos::create_mirror_view(vert_jloc);
      IndexType::HostMirror vert_klocHost =Kokkos::create_mirror_view(vert_kloc);
      IndexType::HostMirror vert_dirnHost =Kokkos::create_mirror_view(vert_dirn);
      RatioType::HostMirror vert_ratoHost =Kokkos::create_mirror_view(vert_rato);

      Kokkos::deep_copy(vert_ilocHost, vert_iloc);
      Kokkos::deep_copy(vert_jlocHost, vert_jloc);
      Kokkos::deep_copy(vert_klocHost, vert_kloc);
      Kokkos::deep_copy(vert_dirnHost, vert_dirn);
      Kokkos::deep_copy(vert_ratoHost, vert_rato);

      int i0=cartcomm.x.rank()*NX;
      int j0=cartcomm.y.rank()*NY;
      int k0=cartcomm.z.rank()*NZ;
      for(int n=0; n<num_vertices; n++) {
        int i=vert_ilocHost(n);
        int j=vert_jlocHost(n);
        int k=vert_klocHost(n);
        if(vert_dirnHost(n)==XEDGE){
          xvVec[n] =   vert_ratoHost(n) *grid.x(i0+i  ) +
                (1.0 - vert_ratoHost(n))*grid.x(i0+i+1) ;
        } else {
          xvVec[n] = grid.x(i0+i);
        }
        if(vert_dirnHost(n)==YEDGE){
          yvVec[n] =   vert_ratoHost(n) *grid.y(j0+j  ) +
                (1.0 - vert_ratoHost(n))*grid.y(j0+j+1) ;
        } else {
          yvVec[n] = grid.y(j0+j);
        }
        if(vert_dirnHost(n)==ZEDGE){
          zvVec[n] =   vert_ratoHost(n) *grid.z(k0+k  ) +
                (1.0 - vert_ratoHost(n))*grid.z(k0+k+1) ;
        } else {
          zvVec[n] = grid.z(k0+k);
        }
      }
      return;
    }

  public:
    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    static std::vector<int> triTable() {
    return std::vector<int> {
       -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  1,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  8,  3,  9,  8,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  3,  1,  2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        9,  2, 10,  0,  2,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        2,  8,  3,  2, 10,  8, 10,  9,  8, -1, -1, -1, -1, -1, -1, -1,
        3, 11,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 11,  2,  8, 11,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  9,  0,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1, 11,  2,  1,  9, 11,  9,  8, 11, -1, -1, -1, -1, -1, -1, -1,
        3, 10,  1, 11, 10,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 10,  1,  0,  8, 10,  8, 11, 10, -1, -1, -1, -1, -1, -1, -1,
        3,  9,  0,  3, 11,  9, 11, 10,  9, -1, -1, -1, -1, -1, -1, -1,
        9,  8, 10, 10,  8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4,  7,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4,  3,  0,  7,  3,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  1,  9,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4,  1,  9,  4,  7,  1,  7,  3,  1, -1, -1, -1, -1, -1, -1, -1,
        1,  2, 10,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        3,  4,  7,  3,  0,  4,  1,  2, 10, -1, -1, -1, -1, -1, -1, -1,
        9,  2, 10,  9,  0,  2,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1,
        2, 10,  9,  2,  9,  7,  2,  7,  3,  7,  9,  4, -1, -1, -1, -1,
        8,  4,  7,  3, 11,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       11,  4,  7, 11,  2,  4,  2,  0,  4, -1, -1, -1, -1, -1, -1, -1,
        9,  0,  1,  8,  4,  7,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1,
        4,  7, 11,  9,  4, 11,  9, 11,  2,  9,  2,  1, -1, -1, -1, -1,
        3, 10,  1,  3, 11, 10,  7,  8,  4, -1, -1, -1, -1, -1, -1, -1,
        1, 11, 10,  1,  4, 11,  1,  0,  4,  7, 11,  4, -1, -1, -1, -1,
        4,  7,  8,  9,  0, 11,  9, 11, 10, 11,  0,  3, -1, -1, -1, -1,
        4,  7, 11,  4, 11,  9,  9, 11, 10, -1, -1, -1, -1, -1, -1, -1,
        9,  5,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        9,  5,  4,  0,  8,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  5,  4,  1,  5,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        8,  5,  4,  8,  3,  5,  3,  1,  5, -1, -1, -1, -1, -1, -1, -1,
        1,  2, 10,  9,  5,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        3,  0,  8,  1,  2, 10,  4,  9,  5, -1, -1, -1, -1, -1, -1, -1,
        5,  2, 10,  5,  4,  2,  4,  0,  2, -1, -1, -1, -1, -1, -1, -1,
        2, 10,  5,  3,  2,  5,  3,  5,  4,  3,  4,  8, -1, -1, -1, -1,
        9,  5,  4,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 11,  2,  0,  8, 11,  4,  9,  5, -1, -1, -1, -1, -1, -1, -1,
        0,  5,  4,  0,  1,  5,  2,  3, 11, -1, -1, -1, -1, -1, -1, -1,
        2,  1,  5,  2,  5,  8,  2,  8, 11,  4,  8,  5, -1, -1, -1, -1,
       10,  3, 11, 10,  1,  3,  9,  5,  4, -1, -1, -1, -1, -1, -1, -1,
        4,  9,  5,  0,  8,  1,  8, 10,  1,  8, 11, 10, -1, -1, -1, -1,
        5,  4,  0,  5,  0, 11,  5, 11, 10, 11,  0,  3, -1, -1, -1, -1,
        5,  4,  8,  5,  8, 10, 10,  8, 11, -1, -1, -1, -1, -1, -1, -1,
        9,  7,  8,  5,  7,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        9,  3,  0,  9,  5,  3,  5,  7,  3, -1, -1, -1, -1, -1, -1, -1,
        0,  7,  8,  0,  1,  7,  1,  5,  7, -1, -1, -1, -1, -1, -1, -1,
        1,  5,  3,  3,  5,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        9,  7,  8,  9,  5,  7, 10,  1,  2, -1, -1, -1, -1, -1, -1, -1,
       10,  1,  2,  9,  5,  0,  5,  3,  0,  5,  7,  3, -1, -1, -1, -1,
        8,  0,  2,  8,  2,  5,  8,  5,  7, 10,  5,  2, -1, -1, -1, -1,
        2, 10,  5,  2,  5,  3,  3,  5,  7, -1, -1, -1, -1, -1, -1, -1,
        7,  9,  5,  7,  8,  9,  3, 11,  2, -1, -1, -1, -1, -1, -1, -1,
        9,  5,  7,  9,  7,  2,  9,  2,  0,  2,  7, 11, -1, -1, -1, -1,
        2,  3, 11,  0,  1,  8,  1,  7,  8,  1,  5,  7, -1, -1, -1, -1,
       11,  2,  1, 11,  1,  7,  7,  1,  5, -1, -1, -1, -1, -1, -1, -1,
        9,  5,  8,  8,  5,  7, 10,  1,  3, 10,  3, 11, -1, -1, -1, -1,
        5,  7,  0,  5,  0,  9,  7, 11,  0,  1,  0, 10, 11, 10,  0, -1,
       11, 10,  0, 11,  0,  3, 10,  5,  0,  8,  0,  7,  5,  7,  0, -1,
       11, 10,  5,  7, 11,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       10,  6,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  3,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        9,  0,  1,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  8,  3,  1,  9,  8,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1,
        1,  6,  5,  2,  6,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  6,  5,  1,  2,  6,  3,  0,  8, -1, -1, -1, -1, -1, -1, -1,
        9,  6,  5,  9,  0,  6,  0,  2,  6, -1, -1, -1, -1, -1, -1, -1,
        5,  9,  8,  5,  8,  2,  5,  2,  6,  3,  2,  8, -1, -1, -1, -1,
        2,  3, 11, 10,  6,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       11,  0,  8, 11,  2,  0, 10,  6,  5, -1, -1, -1, -1, -1, -1, -1,
        0,  1,  9,  2,  3, 11,  5, 10,  6, -1, -1, -1, -1, -1, -1, -1,
        5, 10,  6,  1,  9,  2,  9, 11,  2,  9,  8, 11, -1, -1, -1, -1,
        6,  3, 11,  6,  5,  3,  5,  1,  3, -1, -1, -1, -1, -1, -1, -1,
        0,  8, 11,  0, 11,  5,  0,  5,  1,  5, 11,  6, -1, -1, -1, -1,
        3, 11,  6,  0,  3,  6,  0,  6,  5,  0,  5,  9, -1, -1, -1, -1,
        6,  5,  9,  6,  9, 11, 11,  9,  8, -1, -1, -1, -1, -1, -1, -1,
        5, 10,  6,  4,  7,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4,  3,  0,  4,  7,  3,  6,  5, 10, -1, -1, -1, -1, -1, -1, -1,
        1,  9,  0,  5, 10,  6,  8,  4,  7, -1, -1, -1, -1, -1, -1, -1,
       10,  6,  5,  1,  9,  7,  1,  7,  3,  7,  9,  4, -1, -1, -1, -1,
        6,  1,  2,  6,  5,  1,  4,  7,  8, -1, -1, -1, -1, -1, -1, -1,
        1,  2,  5,  5,  2,  6,  3,  0,  4,  3,  4,  7, -1, -1, -1, -1,
        8,  4,  7,  9,  0,  5,  0,  6,  5,  0,  2,  6, -1, -1, -1, -1,
        7,  3,  9,  7,  9,  4,  3,  2,  9,  5,  9,  6,  2,  6,  9, -1,
        3, 11,  2,  7,  8,  4, 10,  6,  5, -1, -1, -1, -1, -1, -1, -1,
        5, 10,  6,  4,  7,  2,  4,  2,  0,  2,  7, 11, -1, -1, -1, -1,
        0,  1,  9,  4,  7,  8,  2,  3, 11,  5, 10,  6, -1, -1, -1, -1,
        9,  2,  1,  9, 11,  2,  9,  4, 11,  7, 11,  4,  5, 10,  6, -1,
        8,  4,  7,  3, 11,  5,  3,  5,  1,  5, 11,  6, -1, -1, -1, -1,
        5,  1, 11,  5, 11,  6,  1,  0, 11,  7, 11,  4,  0,  4, 11, -1,
        0,  5,  9,  0,  6,  5,  0,  3,  6, 11,  6,  3,  8,  4,  7, -1,
        6,  5,  9,  6,  9, 11,  4,  7,  9,  7, 11,  9, -1, -1, -1, -1,
       10,  4,  9,  6,  4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4, 10,  6,  4,  9, 10,  0,  8,  3, -1, -1, -1, -1, -1, -1, -1,
       10,  0,  1, 10,  6,  0,  6,  4,  0, -1, -1, -1, -1, -1, -1, -1,
        8,  3,  1,  8,  1,  6,  8,  6,  4,  6,  1, 10, -1, -1, -1, -1,
        1,  4,  9,  1,  2,  4,  2,  6,  4, -1, -1, -1, -1, -1, -1, -1,
        3,  0,  8,  1,  2,  9,  2,  4,  9,  2,  6,  4, -1, -1, -1, -1,
        0,  2,  4,  4,  2,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        8,  3,  2,  8,  2,  4,  4,  2,  6, -1, -1, -1, -1, -1, -1, -1,
       10,  4,  9, 10,  6,  4, 11,  2,  3, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  2,  2,  8, 11,  4,  9, 10,  4, 10,  6, -1, -1, -1, -1,
        3, 11,  2,  0,  1,  6,  0,  6,  4,  6,  1, 10, -1, -1, -1, -1,
        6,  4,  1,  6,  1, 10,  4,  8,  1,  2,  1, 11,  8, 11,  1, -1,
        9,  6,  4,  9,  3,  6,  9,  1,  3, 11,  6,  3, -1, -1, -1, -1,
        8, 11,  1,  8,  1,  0, 11,  6,  1,  9,  1,  4,  6,  4,  1, -1,
        3, 11,  6,  3,  6,  0,  0,  6,  4, -1, -1, -1, -1, -1, -1, -1,
        6,  4,  8, 11,  6,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        7, 10,  6,  7,  8, 10,  8,  9, 10, -1, -1, -1, -1, -1, -1, -1,
        0,  7,  3,  0, 10,  7,  0,  9, 10,  6,  7, 10, -1, -1, -1, -1,
       10,  6,  7,  1, 10,  7,  1,  7,  8,  1,  8,  0, -1, -1, -1, -1,
       10,  6,  7, 10,  7,  1,  1,  7,  3, -1, -1, -1, -1, -1, -1, -1,
        1,  2,  6,  1,  6,  8,  1,  8,  9,  8,  6,  7, -1, -1, -1, -1,
        2,  6,  9,  2,  9,  1,  6,  7,  9,  0,  9,  3,  7,  3,  9, -1,
        7,  8,  0,  7,  0,  6,  6,  0,  2, -1, -1, -1, -1, -1, -1, -1,
        7,  3,  2,  6,  7,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        2,  3, 11, 10,  6,  8, 10,  8,  9,  8,  6,  7, -1, -1, -1, -1,
        2,  0,  7,  2,  7, 11,  0,  9,  7,  6,  7, 10,  9, 10,  7, -1,
        1,  8,  0,  1,  7,  8,  1, 10,  7,  6,  7, 10,  2,  3, 11, -1,
       11,  2,  1, 11,  1,  7, 10,  6,  1,  6,  7,  1, -1, -1, -1, -1,
        8,  9,  6,  8,  6,  7,  9,  1,  6, 11,  6,  3,  1,  3,  6, -1,
        0,  9,  1, 11,  6,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        7,  8,  0,  7,  0,  6,  3, 11,  0, 11,  6,  0, -1, -1, -1, -1,
        7, 11,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        7,  6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        3,  0,  8, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  1,  9, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        8,  1,  9,  8,  3,  1, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1,
       10,  1,  2,  6, 11,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  2, 10,  3,  0,  8,  6, 11,  7, -1, -1, -1, -1, -1, -1, -1,
        2,  9,  0,  2, 10,  9,  6, 11,  7, -1, -1, -1, -1, -1, -1, -1,
        6, 11,  7,  2, 10,  3, 10,  8,  3, 10,  9,  8, -1, -1, -1, -1,
        7,  2,  3,  6,  2,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        7,  0,  8,  7,  6,  0,  6,  2,  0, -1, -1, -1, -1, -1, -1, -1,
        2,  7,  6,  2,  3,  7,  0,  1,  9, -1, -1, -1, -1, -1, -1, -1,
        1,  6,  2,  1,  8,  6,  1,  9,  8,  8,  7,  6, -1, -1, -1, -1,
       10,  7,  6, 10,  1,  7,  1,  3,  7, -1, -1, -1, -1, -1, -1, -1,
       10,  7,  6,  1,  7, 10,  1,  8,  7,  1,  0,  8, -1, -1, -1, -1,
        0,  3,  7,  0,  7, 10,  0, 10,  9,  6, 10,  7, -1, -1, -1, -1,
        7,  6, 10,  7, 10,  8,  8, 10,  9, -1, -1, -1, -1, -1, -1, -1,
        6,  8,  4, 11,  8,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        3,  6, 11,  3,  0,  6,  0,  4,  6, -1, -1, -1, -1, -1, -1, -1,
        8,  6, 11,  8,  4,  6,  9,  0,  1, -1, -1, -1, -1, -1, -1, -1,
        9,  4,  6,  9,  6,  3,  9,  3,  1, 11,  3,  6, -1, -1, -1, -1,
        6,  8,  4,  6, 11,  8,  2, 10,  1, -1, -1, -1, -1, -1, -1, -1,
        1,  2, 10,  3,  0, 11,  0,  6, 11,  0,  4,  6, -1, -1, -1, -1,
        4, 11,  8,  4,  6, 11,  0,  2,  9,  2, 10,  9, -1, -1, -1, -1,
       10,  9,  3, 10,  3,  2,  9,  4,  3, 11,  3,  6,  4,  6,  3, -1,
        8,  2,  3,  8,  4,  2,  4,  6,  2, -1, -1, -1, -1, -1, -1, -1,
        0,  4,  2,  4,  6,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  9,  0,  2,  3,  4,  2,  4,  6,  4,  3,  8, -1, -1, -1, -1,
        1,  9,  4,  1,  4,  2,  2,  4,  6, -1, -1, -1, -1, -1, -1, -1,
        8,  1,  3,  8,  6,  1,  8,  4,  6,  6, 10,  1, -1, -1, -1, -1,
       10,  1,  0, 10,  0,  6,  6,  0,  4, -1, -1, -1, -1, -1, -1, -1,
        4,  6,  3,  4,  3,  8,  6, 10,  3,  0,  3,  9, 10,  9,  3, -1,
       10,  9,  4,  6, 10,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4,  9,  5,  7,  6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  3,  4,  9,  5, 11,  7,  6, -1, -1, -1, -1, -1, -1, -1,
        5,  0,  1,  5,  4,  0,  7,  6, 11, -1, -1, -1, -1, -1, -1, -1,
       11,  7,  6,  8,  3,  4,  3,  5,  4,  3,  1,  5, -1, -1, -1, -1,
        9,  5,  4, 10,  1,  2,  7,  6, 11, -1, -1, -1, -1, -1, -1, -1,
        6, 11,  7,  1,  2, 10,  0,  8,  3,  4,  9,  5, -1, -1, -1, -1,
        7,  6, 11,  5,  4, 10,  4,  2, 10,  4,  0,  2, -1, -1, -1, -1,
        3,  4,  8,  3,  5,  4,  3,  2,  5, 10,  5,  2, 11,  7,  6, -1,
        7,  2,  3,  7,  6,  2,  5,  4,  9, -1, -1, -1, -1, -1, -1, -1,
        9,  5,  4,  0,  8,  6,  0,  6,  2,  6,  8,  7, -1, -1, -1, -1,
        3,  6,  2,  3,  7,  6,  1,  5,  0,  5,  4,  0, -1, -1, -1, -1,
        6,  2,  8,  6,  8,  7,  2,  1,  8,  4,  8,  5,  1,  5,  8, -1,
        9,  5,  4, 10,  1,  6,  1,  7,  6,  1,  3,  7, -1, -1, -1, -1,
        1,  6, 10,  1,  7,  6,  1,  0,  7,  8,  7,  0,  9,  5,  4, -1,
        4,  0, 10,  4, 10,  5,  0,  3, 10,  6, 10,  7,  3,  7, 10, -1,
        7,  6, 10,  7, 10,  8,  5,  4, 10,  4,  8, 10, -1, -1, -1, -1,
        6,  9,  5,  6, 11,  9, 11,  8,  9, -1, -1, -1, -1, -1, -1, -1,
        3,  6, 11,  0,  6,  3,  0,  5,  6,  0,  9,  5, -1, -1, -1, -1,
        0, 11,  8,  0,  5, 11,  0,  1,  5,  5,  6, 11, -1, -1, -1, -1,
        6, 11,  3,  6,  3,  5,  5,  3,  1, -1, -1, -1, -1, -1, -1, -1,
        1,  2, 10,  9,  5, 11,  9, 11,  8, 11,  5,  6, -1, -1, -1, -1,
        0, 11,  3,  0,  6, 11,  0,  9,  6,  5,  6,  9,  1,  2, 10, -1,
       11,  8,  5, 11,  5,  6,  8,  0,  5, 10,  5,  2,  0,  2,  5, -1,
        6, 11,  3,  6,  3,  5,  2, 10,  3, 10,  5,  3, -1, -1, -1, -1,
        5,  8,  9,  5,  2,  8,  5,  6,  2,  3,  8,  2, -1, -1, -1, -1,
        9,  5,  6,  9,  6,  0,  0,  6,  2, -1, -1, -1, -1, -1, -1, -1,
        1,  5,  8,  1,  8,  0,  5,  6,  8,  3,  8,  2,  6,  2,  8, -1,
        1,  5,  6,  2,  1,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  3,  6,  1,  6, 10,  3,  8,  6,  5,  6,  9,  8,  9,  6, -1,
       10,  1,  0, 10,  0,  6,  9,  5,  0,  5,  6,  0, -1, -1, -1, -1,
        0,  3,  8,  5,  6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       10,  5,  6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       11,  5, 10,  7,  5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       11,  5, 10, 11,  7,  5,  8,  3,  0, -1, -1, -1, -1, -1, -1, -1,
        5, 11,  7,  5, 10, 11,  1,  9,  0, -1, -1, -1, -1, -1, -1, -1,
       10,  7,  5, 10, 11,  7,  9,  8,  1,  8,  3,  1, -1, -1, -1, -1,
       11,  1,  2, 11,  7,  1,  7,  5,  1, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  3,  1,  2,  7,  1,  7,  5,  7,  2, 11, -1, -1, -1, -1,
        9,  7,  5,  9,  2,  7,  9,  0,  2,  2, 11,  7, -1, -1, -1, -1,
        7,  5,  2,  7,  2, 11,  5,  9,  2,  3,  2,  8,  9,  8,  2, -1,
        2,  5, 10,  2,  3,  5,  3,  7,  5, -1, -1, -1, -1, -1, -1, -1,
        8,  2,  0,  8,  5,  2,  8,  7,  5, 10,  2,  5, -1, -1, -1, -1,
        9,  0,  1,  5, 10,  3,  5,  3,  7,  3, 10,  2, -1, -1, -1, -1,
        9,  8,  2,  9,  2,  1,  8,  7,  2, 10,  2,  5,  7,  5,  2, -1,
        1,  3,  5,  3,  7,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  7,  0,  7,  1,  1,  7,  5, -1, -1, -1, -1, -1, -1, -1,
        9,  0,  3,  9,  3,  5,  5,  3,  7, -1, -1, -1, -1, -1, -1, -1,
        9,  8,  7,  5,  9,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        5,  8,  4,  5, 10,  8, 10, 11,  8, -1, -1, -1, -1, -1, -1, -1,
        5,  0,  4,  5, 11,  0,  5, 10, 11, 11,  3,  0, -1, -1, -1, -1,
        0,  1,  9,  8,  4, 10,  8, 10, 11, 10,  4,  5, -1, -1, -1, -1,
       10, 11,  4, 10,  4,  5, 11,  3,  4,  9,  4,  1,  3,  1,  4, -1,
        2,  5,  1,  2,  8,  5,  2, 11,  8,  4,  5,  8, -1, -1, -1, -1,
        0,  4, 11,  0, 11,  3,  4,  5, 11,  2, 11,  1,  5,  1, 11, -1,
        0,  2,  5,  0,  5,  9,  2, 11,  5,  4,  5,  8, 11,  8,  5, -1,
        9,  4,  5,  2, 11,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        2,  5, 10,  3,  5,  2,  3,  4,  5,  3,  8,  4, -1, -1, -1, -1,
        5, 10,  2,  5,  2,  4,  4,  2,  0, -1, -1, -1, -1, -1, -1, -1,
        3, 10,  2,  3,  5, 10,  3,  8,  5,  4,  5,  8,  0,  1,  9, -1,
        5, 10,  2,  5,  2,  4,  1,  9,  2,  9,  4,  2, -1, -1, -1, -1,
        8,  4,  5,  8,  5,  3,  3,  5,  1, -1, -1, -1, -1, -1, -1, -1,
        0,  4,  5,  1,  0,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        8,  4,  5,  8,  5,  3,  9,  0,  5,  0,  3,  5, -1, -1, -1, -1,
        9,  4,  5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4, 11,  7,  4,  9, 11,  9, 10, 11, -1, -1, -1, -1, -1, -1, -1,
        0,  8,  3,  4,  9,  7,  9, 11,  7,  9, 10, 11, -1, -1, -1, -1,
        1, 10, 11,  1, 11,  4,  1,  4,  0,  7,  4, 11, -1, -1, -1, -1,
        3,  1,  4,  3,  4,  8,  1, 10,  4,  7,  4, 11, 10, 11,  4, -1,
        4, 11,  7,  9, 11,  4,  9,  2, 11,  9,  1,  2, -1, -1, -1, -1,
        9,  7,  4,  9, 11,  7,  9,  1, 11,  2, 11,  1,  0,  8,  3, -1,
       11,  7,  4, 11,  4,  2,  2,  4,  0, -1, -1, -1, -1, -1, -1, -1,
       11,  7,  4, 11,  4,  2,  8,  3,  4,  3,  2,  4, -1, -1, -1, -1,
        2,  9, 10,  2,  7,  9,  2,  3,  7,  7,  4,  9, -1, -1, -1, -1,
        9, 10,  7,  9,  7,  4, 10,  2,  7,  8,  7,  0,  2,  0,  7, -1,
        3,  7, 10,  3, 10,  2,  7,  4, 10,  1, 10,  0,  4,  0, 10, -1,
        1, 10,  2,  8,  7,  4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4,  9,  1,  4,  1,  7,  7,  1,  3, -1, -1, -1, -1, -1, -1, -1,
        4,  9,  1,  4,  1,  7,  0,  8,  1,  8,  7,  1, -1, -1, -1, -1,
        4,  0,  3,  7,  4,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        4,  8,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        9, 10,  8, 10, 11,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        3,  0,  9,  3,  9, 11, 11,  9, 10, -1, -1, -1, -1, -1, -1, -1,
        0,  1, 10,  0, 10,  8,  8, 10, 11, -1, -1, -1, -1, -1, -1, -1,
        3,  1, 10, 11,  3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  2, 11,  1, 11,  9,  9, 11,  8, -1, -1, -1, -1, -1, -1, -1,
        3,  0,  9,  3,  9, 11,  1,  2,  9,  2, 11,  9, -1, -1, -1, -1,
        0,  2, 11,  8,  0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        3,  2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        2,  3,  8,  2,  8, 10, 10,  8,  9, -1, -1, -1, -1, -1, -1, -1,
        9, 10,  2,  0,  9,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        2,  3,  8,  2,  8, 10,  0,  1,  8,  1, 10,  8, -1, -1, -1, -1,
        1, 10,  2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        1,  3,  8,  9,  1,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  9,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0,  3,  8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
       -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    };
  }
};

#endif
