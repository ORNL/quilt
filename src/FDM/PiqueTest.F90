program piquetest
implicit none
real(kind=8), dimension(STRX:ENDX, STRY:ENDY, STRZ:ENDZ, STRV:ENDV) :: ax, by, cz, dv
integer i, j, k, m

do m=STRV, ENDV
  do k=STRZ,ENDZ
    do j=STRY,ENDY
      do i=STRX,ENDX
        ax(i,j,k,m)=i
        by(i,j,k,m)=j
        cz(i,j,k,m)=k
        dv(i,j,k,m)=m
      end do
    end do
  end do
end do

call piquetest_interface(ax, by, cz, dv)

end program
