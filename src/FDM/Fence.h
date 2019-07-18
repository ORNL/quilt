#ifndef FENCE_H
#define FENCE_H

#include "FDM/Yarn.h"
#include "FDM/Tulle.h"
#include "FDM/Twill.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "GlobalVariables.h"
#include "init/AssignBC.h"
#include "FDM/BCClass.h"

// ----------------------------------------------------------------------
//                   Applies boundary condition      
// ----------------------------------------------------------------------
template<int NX, int NY, int NZ>
class Fence {
  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;

    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename Yarn::ScalarFieldType           ScalarFieldType; 
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public:

    //---------------------------------------
    static void apply_bc_x(StridedFieldVarType fl, StridedFieldVarType fr){
      if(NX==1) return;
      BC<NX,NY,NZ> *BCOP_lft=NULL;
      BC<NX,NY,NZ> *BCOP_rgt=NULL;
      AssignBC<NX,NY,NZ>::assign_bc_type(BCOP_lft,param.getstring("bc_x_lft"));
      AssignBC<NX,NY,NZ>::assign_bc_type(BCOP_rgt,param.getstring("bc_x_rgt"));
      int rank=cartcomm.x.rank();
      int size=cartcomm.x.size();
      if(rank==0     ) BCOP_lft->x_lft(fl) ;
      if(rank==size-1) BCOP_rgt->x_rgt(fr) ;
      delete BCOP_lft;
      delete BCOP_rgt;
    };
    //---------------------------------------
    static void apply_bc_y(StridedFieldVarType fl, StridedFieldVarType fr){
      if(NY==1) return;
      BC<NX,NY,NZ> *BCOP_lft=NULL;
      BC<NX,NY,NZ> *BCOP_rgt=NULL;
      AssignBC<NX,NY,NZ>::assign_bc_type(BCOP_lft,param.getstring("bc_y_lft"));
      AssignBC<NX,NY,NZ>::assign_bc_type(BCOP_rgt,param.getstring("bc_y_rgt"));
      int rank=cartcomm.y.rank();
      int size=cartcomm.y.size();
      if(rank==0     ) BCOP_lft->y_lft(fl) ;
      if(rank==size-1) BCOP_rgt->y_rgt(fr) ;
      delete BCOP_lft;
      delete BCOP_rgt;
    };
    //---------------------------------------
    static void apply_bc_z(StridedFieldVarType fl, StridedFieldVarType fr){
      if(NZ==1) return;
      BC<NX,NY,NZ> *BCOP_lft=NULL;
      BC<NX,NY,NZ> *BCOP_rgt=NULL;
      AssignBC<NX,NY,NZ>::assign_bc_type(BCOP_lft,param.getstring("bc_z_lft"));
      AssignBC<NX,NY,NZ>::assign_bc_type(BCOP_rgt,param.getstring("bc_z_rgt"));
      int rank=cartcomm.z.rank();
      int size=cartcomm.z.size();
      if(rank==0     ) BCOP_lft->z_lft(fl) ;
      if(rank==size-1) BCOP_rgt->z_rgt(fr) ;
      delete BCOP_lft;
      delete BCOP_rgt;
    };

    static void apply_bc(ScalarFieldType f) {
      if(!param.getbool("periodic_x")) {
        typename Tulle<NX,NY,NZ>::FieldVarType fp("fp"); 
        StridedFieldVarType fi = Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(fi, f));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType fl = 
                Kokkos::subview(fp, Kokkos::pair<int, int>(0   ,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType fr = 
                Kokkos::subview(fp, Kokkos::pair<int, int>(NX-2,2), Kokkos::ALL(), Kokkos::ALL());
        apply_bc_x(fl, fr);
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(fi,f));
      }
      if(!param.getbool("periodic_y")) {
        typename Tulle<NX,NY,NZ>::FieldVarType fp("fp"); 
        StridedFieldVarType fi = Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(fi, f));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType fl = 
                Kokkos::subview(fp, Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType fr = 
                Kokkos::subview(fp, Kokkos::ALL(), Kokkos::pair<int, int>(NY-2,2), Kokkos::ALL());
        apply_bc_y(fl, fr);
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(fi,f));
      }
      if(!param.getbool("periodic_z")) {
        typename Tulle<NX,NY,NZ>::FieldVarType fp("fp"); 
        StridedFieldVarType fi = Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(fi, f));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType fl = 
                Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType fr = 
                Kokkos::subview(fp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(NZ-2,2));
        apply_bc_z(fl, fr);
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(fi,f));
      }
    };
};

#endif
