#ifndef Average1_H
#define Average1_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// Averaging operators

template<int NX, int NY, int NZ>
class Average1M {
  public:
    static const int NH=1;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>2, "Averaging requires 2+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = 0.5*( f(i,j,k)+f(i-1,j,k) ) ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>2, "Averaging requires 2+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = 0.5*( f(i,j,k)+f(i,j-1,k) ) ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>2, "Averaging requires 2+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = 0.5*( f(i,j,k)+f(i,j,k-1) ) ;
      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if (i==NH+0) df(l) = f(i,j,k) ;
      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if (i==NH+NX-1) df(l) = 0.5*( f(i,j,k)+f(i-1,j,k) ) ;
      }                  
    };                   

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if (j==NH+0) df(l) = f(i,j,k) ;
      }
    };

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if (j==NH+NY-1) df(l) = 0.5*( f(i,j,k)+f(i,j-1,k) ) ;
      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if (k==NH+0) df(l) = f(i,j,k) ;
      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if (k==NH+NZ-1) df(l) = 0.5*( f(i,j,k)+f(i,j,k-1) ) ;
      }
    };
};

template<int NX, int NY, int NZ>
class Average1P {
  public:
    static const int NH=1;
    static constexpr double ap=-1.0/1.0;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    static constexpr double a11 = - 1. / 1. ;
    static constexpr double a10 =   1. / 1. ;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>2, "Averaging requires 2+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = 0.5*( f(i,j,k)+f(i+1,j,k) ) ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>2, "Averaging requires 2+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = 0.5*( f(i,j,k)+f(i,j+1,k) ) ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>2, "Averaging requires 2+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = 0.5*( f(i,j,k)+f(i,j,k+1) ) ;
      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if (i==NH+0) df(l) = 0.5*( f(i,j,k)+f(i+1,j,k) ) ;
      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if (i==NH+NX-1-0) df(l) = f(i,j,k) ;
      }                  
    };                   

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if (j==NH+0) df(l) = 0.5*( f(i,j,k)+f(i,j+1,k) ) ;
      }
    };

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if (j==NH+NY-1-0) df(l) = f(i,j,k) ;
      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if (k==NH+0) df(l) = 0.5*( f(i,j,k)+f(i,j,k+1) ) ;
      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if (k==NH+NZ-1-0) df(l) = f(i,j,k) ;
      }
    };
};

#endif
