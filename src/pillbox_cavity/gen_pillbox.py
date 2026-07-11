import gmsh
import os
import numpy as np
import pandas as pd

class pillbox():
    def __init__(self, L, R):
        self.L = L
        self.R = R
        #self.E = E_field
    
    def generate(self):
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.model.add("pillbox_cav")

        p1 = gmsh.model.geo.addPoint(0, 0, 0)
        p2 = gmsh.model.geo.addPoint(self.L, 0, 0)
        p3 = gmsh.model.geo.addPoint(self.L, self.R, 0)
        p4 = gmsh.model.geo.addPoint(0, self.R, 0)

        l1 = gmsh.model.geo.addLine(p1,p2)
        l2 = gmsh.model.geo.addLine(p2,p3)
        l3 = gmsh.model.geo.addLine(p3,p4)
        l4 = gmsh.model.geo.addLine(p4,p1)

        cl1 = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4])
        s1 = gmsh.model.geo.addPlaneSurface([cl1])

        gmsh.model.geo.synchronize()
        surf_tag = gmsh.model.addPhysicalGroup(2, [s1])
        gmsh.model.setPhysicalName(2, surf_tag, "domain")
        line_tags = [l2, l3, l4,]
        bnd_tag = gmsh.model.addPhysicalGroup(1, line_tags)
        gmsh.model.setPhysicalName(1, bnd_tag, "boundary")

        mesh_size = 0.01*(self.L+self.R) # decrease for finer mesh
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), mesh_size)
  
        gmsh.model.mesh.generate(2)



        out = os.path.expanduser("src/pillbox_cavity/pillbox_shape_new.msh")
        try:
            gmsh.write(out)
            print(f"\nSaved mesh to {out}")
        except Exception as e:
            print("\nError writing mesh:", e)
            # print gmsh last error if available
            try:
                print("Gmsh last error:", gmsh.logger.getLastError())
            except Exception:
                pass

        print(f"Saved mesh to {out}")

        # finalize gmsh
        gmsh.finalize()
