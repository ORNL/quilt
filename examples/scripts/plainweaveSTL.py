#!/usr/bin/python
import sys
import math
import numpy
import stl
from stl import mesh
import random

weave = mesh.Mesh.from_file('5hsT.stl')

maxx=maxy=maxz=-1e50
for p in weave.points:
  maxx = max(p[stl.Dimension.X], maxx)
  maxy = max(p[stl.Dimension.Y], maxy)
  maxz = max(p[stl.Dimension.Z], maxz)

sys.stdout.write("STL max x/y/z are %12.9e %12.9e %12.9e\n" % ( maxx, maxy, maxz));

copies = [mesh.Mesh(weave.data.copy()) for _ in range(9)]
#0 is as is
copies[1].y-=maxy
copies[2].y+=maxy
copies[3].z-=maxz
copies[4].z+=maxz
copies[5].y-=maxy
copies[5].z-=maxz
copies[6].y+=maxy
copies[6].z+=maxz
copies[7].y-=maxy
copies[7].z+=maxz
copies[8].y+=maxy
copies[8].z-=maxz

tiled_weave=mesh.Mesh(numpy.concatenate([copy.data for copy in copies]))
tiled_weave.save('5hsW.stl')

#mirrored_weave = mesh.Mesh(tiled_weave.data.copy())
#mirrored_weave.x=-2.0*maxx+mirrored_weave.x
#mirrored_weave.y=0.5*maxy+mirrored_weave.y
#mirrored_weave.z=0.5*maxz+mirrored_weave.z

#Combine with original weave
#combined_weave=mesh.Mesh(numpy.concatenate([tiled_weave.data,mirrored_weave.data]))
#combined_weave.save('plainW.stl')

#Layer the weaves
copies = [mesh.Mesh(tiled_weave.data.copy()) for _ in range(10)]

random.seed(872)
for i in range(10):
  copies[i].x+=i*maxx
  copies[i].y+=random.uniform(-0.5,0.5)*maxy
  copies[i].z+=random.uniform(-0.5,0.5)*maxz

layered_weave=mesh.Mesh(numpy.concatenate([copy.data for copy in copies]))
layered_weave.save('5hsL.stl')

