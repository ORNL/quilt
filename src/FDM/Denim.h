#ifndef DENIM_H
#define DENIM_H

#include "FDM/Yarn.h"
#include "FDM/Tulle.h"
#include "FDM/Twill.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "GlobalVariables.h"

// ----------------------------------------------------------------------
//  Does ghost zone exchange and applies a FD operator      
// ----------------------------------------------------------------------

template<int NX, int NY, int NZ, template <int,int,int> class FDOperator>
class Denim {
  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;

    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename Yarn::StridedScalarFieldType    Field1DVarType;
    typedef typename Yarn::ScalarFieldType           ScalarFieldType; 
    typedef typename Yarn::VectorFieldType           VectorFieldType; 
    typedef typename Yarn::TensorFieldType           TensorFieldType; 
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

    typedef          FDOperator<NX,NY,NZ> FDOP;
    static const int NH=FDOP::NH; 

    typedef          Twill<NX,NY,NZ,NH> TwillGhost;
    typedef typename TwillGhost::GhostXVarType       GhostXVarType; 
    typedef typename TwillGhost::GhostYVarType       GhostYVarType; 
    typedef typename TwillGhost::GhostZVarType       GhostZVarType; 

  public:

    //---------------------------------------
    static void denimxpack(Field1DVarType f, GhostXVarType glsend, GhostXVarType grsend){
      if(NX!=1) Kokkos::parallel_for(NH*NY*NZ, typename TwillGhost::packghostx(f, glsend, grsend));
    };
    static void denimypack(Field1DVarType f, GhostYVarType glsend, GhostYVarType grsend){
      if(NY!=1) Kokkos::parallel_for(NX*NH*NZ, typename TwillGhost::packghosty(f, glsend, grsend));
    };
    static void denimzpack(Field1DVarType f, GhostZVarType glsend, GhostZVarType grsend){
      if(NZ!=1) Kokkos::parallel_for(NX*NY*NH, typename TwillGhost::packghostz(f, glsend, grsend));
    };

    //---------------------------------------
    static void denimxcomm(GhostXVarType glsend, GhostXVarType grsend, GhostXVarType& glrecv, GhostXVarType& grrecv){
      if(NX==1) return;
      int rank=cartcomm.x.rank();
      int size=cartcomm.x.size();
      if(size==1){
        glrecv=grsend; 
        grrecv=glsend; 
      } else {
        const int NH=FDOP::NH; 
        int lid = (rank-1+size)%size;
        int rid = (rank+1+size)%size;
        boost::mpi::request reqs[4]; 
        typename GhostXVarType::HostMirror Hostglsend=Kokkos::create_mirror_view(glsend);
        typename GhostXVarType::HostMirror Hostgrsend=Kokkos::create_mirror_view(grsend);
        typename GhostXVarType::HostMirror Hostglrecv=Kokkos::create_mirror_view(glrecv);
        typename GhostXVarType::HostMirror Hostgrrecv=Kokkos::create_mirror_view(grrecv);
        Kokkos::deep_copy(Hostglsend, glsend);
        Kokkos::deep_copy(Hostgrsend, grsend);
        reqs[0]=cartcomm.x.isend(lid, 31, (double*) Hostglsend.ptr_on_device(), NH*NY*NZ);
        reqs[1]=cartcomm.x.isend(rid, 32, (double*) Hostgrsend.ptr_on_device(), NH*NY*NZ);
        reqs[2]=cartcomm.x.irecv(lid, 32, (double*) Hostglrecv.ptr_on_device(), NH*NY*NZ);
        reqs[3]=cartcomm.x.irecv(rid, 31, (double*) Hostgrrecv.ptr_on_device(), NH*NY*NZ);
        boost::mpi::wait_all(reqs, reqs+4);
        Kokkos::deep_copy(glrecv,Hostglrecv);
        Kokkos::deep_copy(grrecv,Hostgrrecv);
      }; 
    };
    //---------------------------------------
    static void denimycomm(GhostYVarType glsend, GhostYVarType grsend, GhostYVarType& glrecv, GhostYVarType& grrecv){
      if(NY==1) return;
      int rank=cartcomm.y.rank();
      int size=cartcomm.y.size();
      if(size==1){
        glrecv=grsend; 
        grrecv=glsend; 
      } else {
        const int NH=FDOP::NH; 
        int lid = (rank-1+size)%size;
        int rid = (rank+1+size)%size;
        boost::mpi::request reqs[4]; 
        typename GhostYVarType::HostMirror Hostglsend=Kokkos::create_mirror_view(glsend);
        typename GhostYVarType::HostMirror Hostgrsend=Kokkos::create_mirror_view(grsend);
        typename GhostYVarType::HostMirror Hostglrecv=Kokkos::create_mirror_view(glrecv);
        typename GhostYVarType::HostMirror Hostgrrecv=Kokkos::create_mirror_view(grrecv);
        Kokkos::deep_copy(Hostglsend, glsend);
        Kokkos::deep_copy(Hostgrsend, grsend);
        reqs[0]=cartcomm.y.isend(lid, 33, (double*) Hostglsend.ptr_on_device(), NX*NH*NZ);
        reqs[1]=cartcomm.y.isend(rid, 34, (double*) Hostgrsend.ptr_on_device(), NX*NH*NZ);
        reqs[2]=cartcomm.y.irecv(lid, 34, (double*) Hostglrecv.ptr_on_device(), NX*NH*NZ);
        reqs[3]=cartcomm.y.irecv(rid, 33, (double*) Hostgrrecv.ptr_on_device(), NX*NH*NZ);
        boost::mpi::wait_all(reqs, reqs+4);
        Kokkos::deep_copy(glrecv,Hostglrecv);
        Kokkos::deep_copy(grrecv,Hostgrrecv);
      }
    };
    //---------------------------------------
    static void denimzcomm(GhostZVarType glsend, GhostZVarType grsend, GhostZVarType& glrecv, GhostZVarType& grrecv){
      if(NZ==1) return;
      int rank=cartcomm.z.rank();
      int size=cartcomm.z.size();
      if(size==1){
        glrecv=grsend; 
        grrecv=glsend; 
      } else {
        const int NH=FDOP::NH; 
        int lid = (rank-1+size)%size;
        int rid = (rank+1+size)%size;
        boost::mpi::request reqs[4]; 
        typename GhostZVarType::HostMirror Hostglsend=Kokkos::create_mirror_view(glsend);
        typename GhostZVarType::HostMirror Hostgrsend=Kokkos::create_mirror_view(grsend);
        typename GhostZVarType::HostMirror Hostglrecv=Kokkos::create_mirror_view(glrecv);
        typename GhostZVarType::HostMirror Hostgrrecv=Kokkos::create_mirror_view(grrecv);
        Kokkos::deep_copy(Hostglsend, glsend);
        Kokkos::deep_copy(Hostgrsend, grsend);
        reqs[0]=cartcomm.z.isend(lid, 35, (double*) Hostglsend.ptr_on_device(), NX*NY*NH);
        reqs[1]=cartcomm.z.isend(rid, 36, (double*) Hostgrsend.ptr_on_device(), NX*NY*NH);
        reqs[2]=cartcomm.z.irecv(lid, 36, (double*) Hostglrecv.ptr_on_device(), NX*NY*NH);
        reqs[3]=cartcomm.z.irecv(rid, 35, (double*) Hostgrrecv.ptr_on_device(), NX*NY*NH);
        boost::mpi::wait_all(reqs, reqs+4);
        Kokkos::deep_copy(glrecv,Hostglrecv);
        Kokkos::deep_copy(grrecv,Hostgrrecv);
      }
    };

    //---------------------------------------
    static void denimxcalc(Field1DVarType f, Field1DVarType df, GhostXVarType glrecv, GhostXVarType grrecv, double scale){
      if(NX==1) {
        Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA (const size_type& i) {df(i)=0.0;} );
        return;
      }
      typedef Tulle<NX+2*NH,NY,NZ> TullePadded;
      typename TullePadded::FieldVarType fp("fp"); 
      const int NH=FDOP::NH; 
      StridedFieldVarType fi = 
              Kokkos::subview(fp, Kokkos::pair<int, int>(NH,NH+NX), Kokkos::ALL(), Kokkos::ALL());
      Kokkos::parallel_for(NX*NY*NZ, typename TulleIntrr::weavefield(fi, f));
      Kokkos::parallel_for(NH*NY*NZ, typename TwillGhost::unpackghostx(fp, glrecv, grrecv));
      typename TullePadded::StridedFieldVarType fa = 
              Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
      Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdx(fa, df, scale)); 
      if(param.present("periodic_x") && !param.getbool("periodic_x")) {
        int rank=cartcomm.x.rank();
        int size=cartcomm.x.size();
        if(rank==0     ) Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdx_left_boundary (fa, df, scale));
        if(rank==size-1) Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdx_right_boundary(fa, df, scale));
      }
    };
    //---------------------------------------
    static void denimycalc(Field1DVarType f, Field1DVarType df, GhostYVarType glrecv, GhostYVarType grrecv, double scale){
      if(NY==1) {
        Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA (const size_type& i) {df(i)=0.0;} );
        return;
      }
      typedef Tulle<NX,NY+2*NH,NZ  > TullePadded;
      typename TullePadded::FieldVarType fp("fp"); 
      const int NH=FDOP::NH; 
      StridedFieldVarType fi = 
              Kokkos::subview(fp, Kokkos::ALL(), Kokkos::pair<int, int>(NH,NH+NY), Kokkos::ALL());
      Kokkos::parallel_for(NX*NY*NZ, typename TulleIntrr::weavefield(fi, f));
      Kokkos::parallel_for(NX*NH*NZ, typename TwillGhost::unpackghosty(fp, glrecv, grrecv));
      typename TullePadded::StridedFieldVarType fa = 
              Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
      Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdy(fa, df, scale)); 
      if(param.present("periodic_y") && !param.getbool("periodic_y")) {
        int rank=cartcomm.y.rank();
        int size=cartcomm.y.size();
        if(rank==0     ) Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdy_left_boundary (fa, df, scale));
        if(rank==size-1) Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdy_right_boundary(fa, df, scale));
      }
    };
    //---------------------------------------
    static void denimzcalc(Field1DVarType f, Field1DVarType df, GhostZVarType glrecv, GhostZVarType grrecv, double scale){
      if(NZ==1) {
        Kokkos::parallel_for(NX*NY, KOKKOS_LAMBDA (const size_type& i) {df(i)=0.0;} );
        return;
      }
      typedef Tulle<NX,NY,NZ+2*NH> TullePadded;
      typename TullePadded::FieldVarType fp("fp"); 
      const int NH=FDOP::NH; 
      StridedFieldVarType fi = 
              Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(NH,NH+NZ)); 
      Kokkos::parallel_for(NX*NY*NZ, typename TulleIntrr::weavefield(fi, f));
      Kokkos::parallel_for(NX*NY*NH, typename TwillGhost::unpackghostz(fp, glrecv, grrecv));
      typename TullePadded::StridedFieldVarType fa = 
              Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
      Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdz(fa, df, scale)); 
      if(param.present("periodic_z") && !param.getbool("periodic_z")) {
        int rank=cartcomm.z.rank();
        int size=cartcomm.z.size();
        if(rank==0     ) Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdz_left_boundary (fa, df, scale));
        if(rank==size-1) Kokkos::parallel_for(NX*NY*NZ, typename FDOP::dfdz_right_boundary(fa, df, scale));
      }
    };

    //---------------------------------------
    static void denimx(Field1DVarType f, Field1DVarType df, double scale) {
      GhostXVarType glxsend("glxsend");
      GhostXVarType grxsend("grxsend");
      GhostXVarType glxrecv("glxrecv");
      GhostXVarType grxrecv("grxrecv");
      denimxpack(f, glxsend, grxsend); 
      denimxcomm(glxsend, grxsend, glxrecv, grxrecv); 
      denimxcalc(f, df, glxrecv, grxrecv, scale); 
    }; 
    //---------------------------------------
    static void denimy(Field1DVarType f, Field1DVarType df, const double scale) {
      GhostYVarType glysend("glysend");
      GhostYVarType grysend("grysend");
      GhostYVarType glyrecv("glyrecv");
      GhostYVarType gryrecv("gryrecv");
      denimypack(f, glysend, grysend); 
      denimycomm(glysend, grysend, glyrecv, gryrecv); 
      denimycalc(f, df, glyrecv, gryrecv, scale); 
    }; 
    //---------------------------------------
    static void denimz(Field1DVarType f, Field1DVarType df, const double scale) {
      GhostZVarType glzsend("glzsend");
      GhostZVarType grzsend("grzsend");
      GhostZVarType glzrecv("glzrecv");
      GhostZVarType grzrecv("grzrecv");
      denimzpack(f, glzsend, grzsend); 
      denimzcomm(glzsend, grzsend, glzrecv, grzrecv); 
      denimzcalc(f, df, glzrecv, grzrecv, scale); 
    }; 

    //---------------------------------------
    static void denimxyz(Field1DVarType f, Field1DVarType df[3], const double scale[3]) {
      GhostXVarType glxsend("glxsend");
      GhostXVarType grxsend("grxsend");
      GhostXVarType glxrecv("glxrecv");
      GhostXVarType grxrecv("grxrecv");
      GhostYVarType glysend("glysend");
      GhostYVarType grysend("grysend");
      GhostYVarType glyrecv("glyrecv");
      GhostYVarType gryrecv("gryrecv");
      GhostZVarType glzsend("glzsend");
      GhostZVarType grzsend("grzsend");
      GhostZVarType glzrecv("glzrecv");
      GhostZVarType grzrecv("grzrecv");
      denimxpack(f, glxsend, grxsend); 
      denimypack(f, glysend, grysend); 
      denimzpack(f, glzsend, grzsend); 
      denimxcomm(glxsend, grxsend, glxrecv, grxrecv); 
      denimycomm(glysend, grysend, glyrecv, gryrecv); 
      denimzcomm(glzsend, grzsend, glzrecv, grzrecv); 
      denimxcalc(f, df[0], glxrecv, grxrecv, scale[0]); 
      denimycalc(f, df[1], glyrecv, gryrecv, scale[1]); 
      denimzcalc(f, df[2], glzrecv, grzrecv, scale[2]); 
    }; 

    // RSA cleanup lot of these datatypes. We dont need all these interfaces
    //---------------------------------------
    static void denimxyz(ScalarFieldType f, ScalarFieldType dfg[3], const double scale[3]) {
      Field1DVarType df[3] = {
              Kokkos::subview(dfg[0], Kokkos::ALL()),
              Kokkos::subview(dfg[1], Kokkos::ALL()),
              Kokkos::subview(dfg[2], Kokkos::ALL())
              };
      denimxyz(f, df, scale);
    };

    //---------------------------------------
    static void denimxyz(Field1DVarType f, VectorFieldType dfg, const double scale[3]) {
      Field1DVarType df[3] = {
              Kokkos::subview(dfg, Kokkos::ALL(), 0),
              Kokkos::subview(dfg, Kokkos::ALL(), 1),
              Kokkos::subview(dfg, Kokkos::ALL(), 2)
              };
      denimxyz(f, df, scale);
    };

    //---------------------------------------
    static void denimxyz(ScalarFieldType f, VectorFieldType dfg, const double scale[3]) {
      Field1DVarType df[3] = {
              Kokkos::subview(dfg, Kokkos::ALL(), 0),
              Kokkos::subview(dfg, Kokkos::ALL(), 1),
              Kokkos::subview(dfg, Kokkos::ALL(), 2)
              };
      denimxyz(f, df, scale);
    };

    //---------------------------------------
    static void denimxyz(int NV, VectorFieldType fg, TensorFieldType dfg, const double scale[3]) {
      for(int i=0; i<NV; i++){
      Field1DVarType f=
              Kokkos::subview( fg, Kokkos::ALL(), i);
      Field1DVarType df[3] = {
              Kokkos::subview(dfg, Kokkos::ALL(), i, 0),
              Kokkos::subview(dfg, Kokkos::ALL(), i, 1),
              Kokkos::subview(dfg, Kokkos::ALL(), i, 2)
              };
      denimxyz(f, df, scale);
      };
    };
};

#endif
