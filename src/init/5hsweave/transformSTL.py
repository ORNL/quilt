#!/usr/bin/python
import sys
import math
import numpy
import stl
from stl import mesh


def findbounds(weave):
  global minx, miny, minz
  global maxx, maxy, maxz
  minx=numpy.min(weave.x)
  miny=numpy.min(weave.y)
  minz=numpy.min(weave.z)
  maxx=numpy.max(weave.x)
  maxy=numpy.max(weave.y)
  maxz=numpy.max(weave.z)
  print("Number of triangles in STL %d" % (len(weave)))
  print("STL min x/y/z are % 12.9e % 12.9e % 12.9e" % ( minx, miny, minz));
  print("STL max x/y/z are % 12.9e % 12.9e % 12.9e" % ( maxx, maxy, maxz));

#----------------------------------------------------------------------
warp = mesh.Mesh.from_file('5hs_50unif_warp1.stl')
findbounds(warp)

rid = [ index for index, normal in enumerate(warp.normals)       \
    if abs(numpy.dot(normal,[1,0,0])/numpy.linalg.norm(normal)) > 0.99 ]
copies=numpy.delete(warp.data, rid)
warp=mesh.Mesh(copies)
findbounds(warp)

#Rotate around Y-axis to swap X and Z, make the weave in yz plane
warp.rotate([0.0, 1.0, 0.0], math.radians(90.0))
findbounds(warp)

warp.translate([-0.5*(minx+maxx), -0.5*(miny+maxy), -minz])
findbounds(warp)

#Scale the zmax to be 25.0
warp.z*=25.0/maxz
findbounds(warp)
lenz=maxz
print("lenz should be 25.0 => ", lenz)

weft=mesh.Mesh(warp.data.copy())
weft.rotate([1.0,0.0,0.0], math.radians(90.0))
weft.rotate([0.0,1.0,0.0], math.radians(180.0))

#Center the warp
warp.translate([0.0, lenz/10.0, 0.0])
weft.translate([0.0, 0.0, lenz/10.0])

copies = [mesh.Mesh(warp.data.copy()) for _ in range(3)]
#0 is as is
copies[1].z-=lenz
copies[2].z+=lenz
warp=mesh.Mesh(numpy.concatenate([copy.data for copy in copies]))
findbounds(warp)

copies = [mesh.Mesh(weft.data.copy()) for _ in range(3)]
#0 is as is
copies[1].y-=lenz
copies[2].y+=lenz
weft=mesh.Mesh(numpy.concatenate([copy.data for copy in copies]))
findbounds(weft)

for i in range(5):
  print("warp loop ",i)
  offset=[0,2,4,1,3]
  weave=mesh.Mesh(warp.data.copy())
  weave.z+=(0.5+i)*lenz/5.0
  rid = [ index for index, zv in enumerate(weave.z)                \
      if not ( ( zv[0] > 0-lenz/12.0 and zv[0] < lenz+lenz/12.0) or \
               ( zv[1] > 0-lenz/12.0 and zv[1] < lenz+lenz/12.0) or \
               ( zv[2] > 0-lenz/12.0 and zv[2] < lenz+lenz/12.0)    ) ]
  copies=numpy.delete(weave.data, rid)
  weave=mesh.Mesh(copies)
  #weave.y+=lenz*offset[i]/5.0
  weave.save('uwarp'+str(offset[i])+'.stl')
  findbounds(weave)

for i in range(5):
  print("weft loop ",i)
  offset=[0,3,1,4,2]
  weave=mesh.Mesh(weft.data.copy())
  weave.y+=(0.5+i)*lenz/5.0
  rid = [ index for index, yv in enumerate(weave.y)                \
      if not ( ( yv[0] > 0-lenz/12.0 and yv[0] < lenz+lenz/12.0) or \
               ( yv[1] > 0-lenz/12.0 and yv[1] < lenz+lenz/12.0) or \
               ( yv[2] > 0-lenz/12.0 and yv[2] < lenz+lenz/12.0)    ) ]
  copies=numpy.delete(weave.data, rid)
  weave=mesh.Mesh(copies)
  #weave.z+=lenz*offset[i]/5.0
  weave.save('uweft'+str(offset[i])+'.stl')
  findbounds(weave)

