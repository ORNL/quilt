#ifndef FLOWFENCE_H
#define FLOWFENCE_H

#include "FDM/Yarn.h"
#include "FDM/Tulle.h"
#include "FDM/Twill.h"
#include "FDM/Corduroy.h"
#include "RunParams.h"
#include "GlobalVariables.h"
#include "init/AssignFlowBC.h"
#include "FDM/FlowBCClass.h"

// ----------------------------------------------------------------------
//                   Applies boundary condition      
// ----------------------------------------------------------------------
template<int NX, int NY, int NZ>
class FlowFence {
  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;

    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename Yarn::ScalarFieldType           ScalarFieldType; 
    typedef typename Kokkos::View<double**> StaggeredVectorType; 
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public:

    //---------------------------------------
    static void apply_bc_x_lft( StridedFieldVarType U,
                                StridedFieldVarType V,
                                StridedFieldVarType W,
                                StridedFieldVarType P ) {
      if(NX==1) return;
      FlowBC<NX,NY,NZ> *BCOP=NULL;
      AssignFlowBC<NX,NY,NZ>::assign_bc_type(BCOP,param.getstring("bc_flow_x_lft"));
      int rank=cartcomm.x.rank();
      int size=cartcomm.x.size();
      if(rank==0     ) BCOP->x_lft(U,V,W,P) ;
      delete BCOP;
    };
    static void apply_bc_x_rgt( StridedFieldVarType U,
                                StridedFieldVarType V,
                                StridedFieldVarType W,
                                StridedFieldVarType P ) {
      if(NX==1) return;
      FlowBC<NX,NY,NZ> *BCOP=NULL;
      AssignFlowBC<NX,NY,NZ>::assign_bc_type(BCOP,param.getstring("bc_flow_x_rgt"));
      int rank=cartcomm.x.rank();
      int size=cartcomm.x.size();
      if(rank==size-1) BCOP->x_rgt(U,V,W,P) ;
      delete BCOP;
    };
    //---------------------------------------
    static void apply_bc_y_lft( StridedFieldVarType U,
                                StridedFieldVarType V,
                                StridedFieldVarType W,
                                StridedFieldVarType P ) {
      if(NY==1) return;
      FlowBC<NX,NY,NZ> *BCOP=NULL;
      AssignFlowBC<NX,NY,NZ>::assign_bc_type(BCOP,param.getstring("bc_flow_y_lft"));
      int rank=cartcomm.y.rank();
      int size=cartcomm.y.size();
      if(rank==0     ) BCOP->y_lft(U,V,W,P) ;
      delete BCOP;
    };
    static void apply_bc_y_rgt( StridedFieldVarType U,
                                StridedFieldVarType V,
                                StridedFieldVarType W,
                                StridedFieldVarType P ) {
      if(NY==1) return;
      FlowBC<NX,NY,NZ> *BCOP=NULL;
      AssignFlowBC<NX,NY,NZ>::assign_bc_type(BCOP,param.getstring("bc_flow_y_rgt"));
      int rank=cartcomm.y.rank();
      int size=cartcomm.y.size();
      if(rank==size-1) BCOP->y_rgt(U,V,W,P) ;
      delete BCOP;
    };
    //---------------------------------------
    static void apply_bc_z_lft( StridedFieldVarType U,
                                StridedFieldVarType V,
                                StridedFieldVarType W,
                                StridedFieldVarType P ) {
      if(NZ==1) return;
      FlowBC<NX,NY,NZ> *BCOP=NULL;
      AssignFlowBC<NX,NY,NZ>::assign_bc_type(BCOP,param.getstring("bc_flow_z_lft"));
      int rank=cartcomm.z.rank();
      int size=cartcomm.z.size();
      if(rank==0     ) BCOP->z_lft(U,V,W,P) ;
      delete BCOP;
    };
    static void apply_bc_z_rgt( StridedFieldVarType U,
                                StridedFieldVarType V,
                                StridedFieldVarType W,
                                StridedFieldVarType P ) {
      if(NZ==1) return;
      FlowBC<NX,NY,NZ> *BCOP=NULL;
      AssignFlowBC<NX,NY,NZ>::assign_bc_type(BCOP,param.getstring("bc_flow_z_rgt"));
      int rank=cartcomm.z.rank();
      int size=cartcomm.z.size();
      if(rank==size-1) BCOP->z_rgt(U,V,W,P) ;
      delete BCOP;
    };
    //---------------------------------------

    static void apply_bc( Yarn::StridedScalarFieldType U,
                          Yarn::StridedScalarFieldType V,   
                          Yarn::StridedScalarFieldType W,   
                          Yarn::ScalarFieldType P,
                          std::string on = "pressure_velocity") {   
      if(!param.getbool("periodic_x")) {
        typename Tulle<NX,NY,NZ>::FieldVarType Up("Up"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Vp("Vp"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Wp("Wp"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Pp("Pp"); 
        StridedFieldVarType Ui = Kokkos::subview(Up, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Vi = Kokkos::subview(Vp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Wi = Kokkos::subview(Wp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Pi = Kokkos::subview(Pp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Ui, U));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Vi, V));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Wi, W));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Pi, P));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Ul = 
                 Kokkos::subview(Up, Kokkos::pair<int, int>(0   ,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Vl = 
                 Kokkos::subview(Vp, Kokkos::pair<int, int>(0   ,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Wl = 
                 Kokkos::subview(Wp, Kokkos::pair<int, int>(0   ,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Pl = 
                 Kokkos::subview(Pp, Kokkos::pair<int, int>(0   ,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Ur = 
                 Kokkos::subview(Up, Kokkos::pair<int, int>(NX-2,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Vr = 
                 Kokkos::subview(Vp, Kokkos::pair<int, int>(NX-2,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Wr = 
                 Kokkos::subview(Wp, Kokkos::pair<int, int>(NX-2,2), Kokkos::ALL(), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Pr = 
                 Kokkos::subview(Pp, Kokkos::pair<int, int>(NX-2,2), Kokkos::ALL(), Kokkos::ALL());
        apply_bc_x_lft(Ul, Vl, Wl, Pl);
        apply_bc_x_rgt(Ur, Vr, Wr, Pr);
        if(on=="pressure_velocity") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Ui,U));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Vi,V));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Wi,W));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Pi,P));
        } else if(on=="pressure") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Pi,P));
        } else if(on=="velocity") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Ui,U));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Vi,V));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Wi,W));
        } else {
          exit(EXIT_FAILURE);
        }
      }
      if(!param.getbool("periodic_y")) {
        typename Tulle<NX,NY,NZ>::FieldVarType Up("Up"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Vp("Vp"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Wp("Wp"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Pp("Pp"); 
        StridedFieldVarType Ui = Kokkos::subview(Up, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Vi = Kokkos::subview(Vp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Wi = Kokkos::subview(Wp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Pi = Kokkos::subview(Pp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Ui, U));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Vi, V));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Wi, W));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Pi, P));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Ul = 
                 Kokkos::subview(Up, Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Vl = 
                 Kokkos::subview(Vp, Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Wl = 
                 Kokkos::subview(Wp, Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Pl = 
                 Kokkos::subview(Pp, Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Ur = 
                 Kokkos::subview(Up, Kokkos::ALL(), Kokkos::pair<int, int>(NY-2,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Vr = 
                 Kokkos::subview(Vp, Kokkos::ALL(), Kokkos::pair<int, int>(NY-2,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Wr = 
                 Kokkos::subview(Wp, Kokkos::ALL(), Kokkos::pair<int, int>(NY-2,2), Kokkos::ALL());
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Pr = 
                 Kokkos::subview(Pp, Kokkos::ALL(), Kokkos::pair<int, int>(NY-2,2), Kokkos::ALL());
        apply_bc_y_lft(Ul, Vl, Wl, Pl);
        apply_bc_y_rgt(Ur, Vr, Wr, Pr);
        if(on=="pressure_velocity") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Ui,U));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Vi,V));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Wi,W));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Pi,P));
        } else if(on=="pressure") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Pi,P));
        } else if(on=="velocity") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Ui,U));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Vi,V));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Wi,W));
        } else {
          exit(EXIT_FAILURE);
        }
      }
      if(!param.getbool("periodic_z")) {
        typename Tulle<NX,NY,NZ>::FieldVarType Up("Up"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Vp("Vp"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Wp("Wp"); 
        typename Tulle<NX,NY,NZ>::FieldVarType Pp("Pp"); 
        StridedFieldVarType Ui = Kokkos::subview(Up, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Vi = Kokkos::subview(Vp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Wi = Kokkos::subview(Wp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        StridedFieldVarType Pi = Kokkos::subview(Pp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Ui, U));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Vi, V));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Wi, W));
        Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::weavefield(Pi, P));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Ul = 
                 Kokkos::subview(Up, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Vl = 
                 Kokkos::subview(Vp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Wl = 
                 Kokkos::subview(Wp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Pl = 
                 Kokkos::subview(Pp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(0   ,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Ur = 
                 Kokkos::subview(Up, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(NZ-2,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Vr = 
                 Kokkos::subview(Vp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(NZ-2,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Wr = 
                 Kokkos::subview(Wp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(NZ-2,2));
        typename Tulle<NX,NY,NZ>::StridedFieldVarType Pr = 
                 Kokkos::subview(Pp, Kokkos::ALL(), Kokkos::ALL(), Kokkos::pair<int, int>(NZ-2,2));
        apply_bc_z_lft(Ul, Vl, Wl, Pl);
        apply_bc_z_rgt(Ur, Vr, Wr, Pr);
        if(on=="pressure_velocity") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Ui,U));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Vi,V));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Wi,W));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Pi,P));
        } else if(on=="pressure") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Pi,P));
        } else if(on=="velocity") {
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Ui,U));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Vi,V));
          Kokkos::parallel_for(NX*NY*NZ, typename Tulle<NX,NY,NZ>::unweavefield(Wi,W));
        } else {
          exit(EXIT_FAILURE);
        }
      }
    };
    static void apply_bc( StaggeredVectorType UVW,
                          Yarn::ScalarFieldType P,
                          std::string on = "pressure_velocity") {
      apply_bc( Kokkos::subview(UVW, Kokkos::ALL(), 0),
                Kokkos::subview(UVW, Kokkos::ALL(), 1),
                Kokkos::subview(UVW, Kokkos::ALL(), 2),
                P,
                on );
    }
};

#endif
