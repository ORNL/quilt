#ifndef CENTDERV4_H
#define CENTDERV4_H

#include "Tulle.h"

// ----------------------------------------------------------------------
//  4th order centered finite difference method for second derivative
//  1st order at the boundaries
// ----------------------------------------------------------------------

template<int NX, int NY, int NZ>
class CentDerv4 {
  public:
    static const int NH=2;

  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;

    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    static constexpr double ap2 = -1./12. ;
    static constexpr double ap1 =  2./ 3. ;
    static constexpr double a00 =  0.     ;
    static constexpr double am1 = -2./ 3. ;
    static constexpr double am2 =  1./12. ;
    static constexpr double ae =   1./ 2. ;
    static constexpr double aw =  -1./ 2. ;
    static constexpr double ap =   0.     ;

  public: 
    //---------------------------------------
    struct dfdx{
      static_assert(NX==1 || NX>5, "Cent2Derv requires 5+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = ( ap2*f(i+2,j,k)
                + ap1*f(i+1,j,k)
                + a00*f(i  ,j,k)
                + am1*f(i-1,j,k)
                + am2*f(i-2,j,k) )*scale;
      }
    };

    //---------------------------------------
    struct dfdy{
      static_assert(NY==1 || NY>5, "CentDerv2 requires 5+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = ( ap2*f(i,j+2,k)
                + ap1*f(i,j+1,k)
                + a00*f(i,j  ,k)
                + am1*f(i,j-1,k)
                + am2*f(i,j-2,k) )*scale;
      }
    };

    //---------------------------------------
    struct dfdz{
      static_assert(NZ==1 || NZ>5, "CentDerv2 requires 5+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = ( ap2*f(i,j,k+2)
                + ap1*f(i,j,k+1)
                + a00*f(i,j,k  )
                + am1*f(i,j,k-1)
                + am2*f(i,j,k-2) )*scale;
      }
    };

    //---------------------------------------
    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if(i==NH+NX+0) df(l) = 0.0;
        if(i==NH+NX+1) df(l) = ( ae*f(i+1,j,k) 
                               + ap*f(i  ,j,k)
                               + aw*f(i-1,j,k) )*scale;
      }
    };

    //---------------------------------------
    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if(i==NH+NX-1-0) df(l) = 0.0;
        if(i==NH+NX-1-1) df(l) = ( ae*f(i+1,j,k) 
                                 + ap*f(i  ,j,k)
                                 + aw*f(i-1,j,k) )*scale;
      }
    };

    //---------------------------------------
    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if(j==NH+NY+0) df(l) = 0.0;
        if(j==NH+NY+1) df(l) = ( ae*f(i,j+1,k) 
                               + ap*f(i,j  ,k)
                               + aw*f(i,j-1,k) )*scale;
      }
    };
    //---------------------------------------
    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if(j==NH+NY-1-0) df(l) = 0.0;
        if(j==NH+NY-1-1) df(l) = ( ae*f(i,j+1,k) 
                                 + ap*f(i,j  ,k)
                                 + aw*f(i,j-1,k) )*scale;
      }
    };

    //---------------------------------------
    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if(k==NH+NZ+0) df(l) = 0.0;
        if(k==NH+NZ+1) df(l) = ( ae*f(i,j,k+1) 
                               + ap*f(i,j,k  )
                               + aw*f(i,j,k-1) )*scale;
      }
    };
    //---------------------------------------
    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if(k==NH+NZ-1-0) df(l) = 0.0;
        if(k==NH+NZ-1-1) df(l) = ( ae*f(i,j,k+1) 
                                 + ap*f(i,j,k  )
                                 + aw*f(i,j,k-1) )*scale;
      }
    };
};

#endif
