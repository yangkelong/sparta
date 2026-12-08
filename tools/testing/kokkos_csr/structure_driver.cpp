#include "mpi.h"
#include "sparta.h"
#include "input.h"
#include "library.h"
#include "particle_kokkos.h"
#include "grid_kokkos.h"
#include "collide.h"
#include "update.h"
#include "kokkos_type.h"
#include "sparta_masks.h"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace SPARTA_NS;
static void require(bool pass,const std::string &why) {
  if (!pass) throw std::runtime_error(why);
}
static void command(SPARTA &s,const std::string &line) { s.input->one(line.c_str()); }
static auto& particles(SPARTA &s) { return *static_cast<ParticleKokkos*>(s.particle); }
static auto& grid(SPARTA &s) { return *static_cast<GridKokkos*>(s.grid); }

static void validate(SPARTA &s,const std::string &name,bool csr,bool capacity_rows=false) {
  auto &p=particles(s); auto &g=grid(s);
  static_assert(sizeof(decltype(g.d_plist_offsets)::non_const_value_type)>=8,
                "CSR offsets must support more than 2^31 entries");
  p.sync(Host,PARTICLE_MASK|CUSTOM_MASK);
  auto count=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),g.d_cellcount);
  auto offsets=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),g.d_plist_offsets);
  auto ids=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),g.d_plist_ids);
  auto rectangle=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),g.d_plist);
  std::vector<int> seen(p.nlocal,0);
  std::size_t total=0;
  if (csr) {
    require(g.d_plist.size()==0,name+": NR unexpectedly retains rectangular table");
    require(offsets.extent(0)>=std::size_t(g.nlocal)+1,name+": missing sentinel offset");
    require(offsets[0]==0,name+": offset[0] is not zero");
  } else {
    require(g.d_plist.extent(0)>=std::size_t(g.nlocal),name+": rectangular fallback absent");
    require(g.d_plist_offsets.size()==0 && g.d_plist_ids.size()==0,
            name+": rectangular fallback retains CSR storage");
  }
  for (int c=0;c<g.nlocal;c++) {
    require(count[c]>=0,name+": negative count");
    if (csr) {
      require(offsets[c+1]>=offsets[c],name+": decreasing offsets");
      require(capacity_rows ? offsets[c+1]-offsets[c]>=std::size_t(count[c]) :
              offsets[c+1]-offsets[c]==std::size_t(count[c]),name+": row length mismatch");
      require(offsets[c+1]<=ids.extent(0),name+": row exceeds ID capacity");
    }
    for (int k=0;k<count[c];k++) {
      int id=csr?ids[offsets[c]+k]:rectangle(c,k);
      require(id>=0 && id<p.nlocal,name+": invalid local particle index");
      require(++seen[id]==1,name+": duplicate particle index");
      require(p.particles[id].icell==c,name+": particle belongs to another cell");
      total++;
    }
  }
  require(total==std::size_t(p.nlocal),name+": particle count not conserved");
  if(csr && !capacity_rows) require(offsets[g.nlocal]==total,name+": sentinel differs from N");
  for(int hits:seen) require(hits==1,name+": particle missing from lists");
  std::cout<<"PASS "<<name<<" G="<<g.nlocal<<" N="<<p.nlocal
           <<" IDs_capacity="<<g.d_plist_ids.extent(0)
           <<" offsets_capacity="<<g.d_plist_offsets.extent(0)
           <<" rectangular_entries="<<g.d_plist.size()<<'\n';
}
static void sort(SPARTA &s) {
  particles(s).sorted_kk=0;
  particles(s).sort_kokkos();
  Kokkos::fence();
}
static void add(SPARTA &s,int n,int firstid,int cell) {
  auto &p=particles(s); auto &g=grid(s);
  p.sync(Host,PARTICLE_MASK|CUSTOM_MASK);
  double x[3],v[3]={0,0,0};
  for(int d=0;d<3;d++) x[d]=.5*(g.cells[cell].lo[d]+g.cells[cell].hi[d]);
  for(int i=0;i<n;i++) p.add_particle(firstid+i,0,cell,x,v,0,0);
  p.nglobal=p.nlocal;
  p.modify(Host,PARTICLE_MASK|CUSTOM_MASK);
}
static void distribute(SPARTA &s,bool dense) {
  auto &p=particles(s);auto &g=grid(s);
  p.sync(Host,PARTICLE_MASK|CUSTOM_MASK);
  for(int i=0;i<p.nlocal;i++) {
    int c=dense?0:(p.particles[i].id*37)%g.nlocal;
    p.particles[i].icell=c;
    for(int d=0;d<3;d++) p.particles[i].x[d]=.5*(g.cells[c].lo[d]+g.cells[c].hi[d]);
  }
  p.modify(Host,PARTICLE_MASK);
}
static std::array<int,4> make_custom(SPARTA &s) {
  auto &p=particles(s);std::array<int,4> a;
  char iv[]="marker_iv",ia[]="marker_ia",dv[]="marker_dv",da[]="marker_da";
  a[0]=p.add_custom(iv,0,0);a[1]=p.add_custom(ia,0,2);
  a[2]=p.add_custom(dv,1,0);a[3]=p.add_custom(da,1,2);
  p.sync(Host,PARTICLE_MASK|CUSTOM_MASK);
  for(int i=0;i<p.nlocal;i++) {
    const int id=p.particles[i].id;
    p.eivec[p.ewhich[a[0]]][i]=id*3;
    p.eiarray[p.ewhich[a[1]]][i][0]=id*5;
    p.eiarray[p.ewhich[a[1]]][i][1]=-id;
    p.edvec[p.ewhich[a[2]]][i]=id+.25;
    p.edarray[p.ewhich[a[3]]][i][0]=id+.5;
    p.edarray[p.ewhich[a[3]]][i][1]=-id-.75;
  }
  p.modify(Host,CUSTOM_MASK);
  return a;
}
static void verify_custom(SPARTA &s,const std::array<int,4> &a) {
  auto &p=particles(s);p.sync(Host,PARTICLE_MASK|CUSTOM_MASK);
  for(int i=0;i<p.nlocal;i++) {
    const int id=p.particles[i].id;
    require(p.eivec[p.ewhich[a[0]]][i]==id*3,"ivec reorder corruption");
    require(p.eiarray[p.ewhich[a[1]]][i][0]==id*5,"iarray column0 corruption");
    require(p.eiarray[p.ewhich[a[1]]][i][1]==-id,"iarray column1 corruption");
    require(p.edvec[p.ewhich[a[2]]][i]==id+.25,"dvec reorder corruption");
    require(p.edarray[p.ewhich[a[3]]][i][0]==id+.5,"darray column0 corruption");
    require(p.edarray[p.ewhich[a[3]]][i][1]==-id-.75,"darray column1 corruption");
  }
  std::cout<<"PASS custom vectors and arrays stay attached to particle IDs\n";
}
int main(int argc,char**argv) {
  MPI_Init(&argc,&argv);
  int result=0;
  try {
    require(argc==2 || (argc==3 && std::string(argv[2])=="--gpu"),
            "usage: structure-driver /absolute/source/root [--gpu]");
    const std::string data=std::string(argv[1])+"/examples/qk/";
    std::vector<std::string> args={"csr-structure","-k","on","-sf","kk","-screen","none","-log","none"};
    if(argc==3) {
      args.insert(args.begin()+3,{"g","1"});
      args.insert(args.end(),{"-pk","kokkos","gpu/aware","no"});
    }
    std::vector<char*> av;for(auto &a:args) av.push_back(a.data());
    {
      SPARTA s(av.size(),av.data(),MPI_COMM_WORLD);
      for(const char*line:{"seed 12345","dimension 3","boundary rr rr rr",
          "create_box 0 .0001 0 .0001 0 .0001","create_grid 16 16 16"}) command(s,line);
      command(s,"species "+data+"air.species N2 N");
      command(s,"mixture air N2 N temp 20000");
      command(s,"collide vss air "+data+"air.vss");
      command(s,"react none");
      s.init();
      auto &p=particles(s);auto &g=grid(s);
      sort(s);validate(s,"all cells empty",true);
      const int realcells=g.nlocal;
      g.nlocal=0;sort(s);validate(s,"zero-local-cell shape",true);g.nlocal=realcells;
      add(s,2000,1,0);sort(s);validate(s,"high PPC cell and 4095 empty cells",true);
      auto old_ids=g.d_plist_ids.data();auto old_offsets=g.d_plist_offsets.data();
      for(int pass=0;pass<5;pass++) sort(s);
      require(old_ids==g.d_plist_ids.data() && old_offsets==g.d_plist_offsets.data(),"same-size sort reallocates CSR views");
      std::cout<<"PASS repeated sort reuses CSR allocations\n";
      distribute(s,false);sort(s);validate(s,"same N different distribution",true);
      require(old_ids==g.d_plist_ids.data(),"redistribution reallocated ID storage");
      add(s,5000,2001,0);sort(s);validate(s,"N grows",true);
      auto custom=make_custom(s);
      command(s,"global particle/reorder 1");
      s.update->ntimestep=1;sort(s);validate(s,"reorder",true);verify_custom(s,custom);
      command(s,"react qk "+data+"air.tce");
      command(s,"collide_modify partners subcell");
      s.init();
      sort(s);validate(s,"NR to QK compact sort",true);verify_custom(s,custom);
      distribute(s,false);
      command(s,"global fnum 1.0e9");
      command(s,"timestep 7.0e-9");
      const int before_qk=p.nlocal;
      command(s,"run 1");
      validate(s,"QK capacity rows after collision",true,true);verify_custom(s,custom);
      require(s.collide->nattempt_one>0,"QK capacity fixture did not exercise positive attempt counts");
      auto qk_offsets=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),g.d_plist_offsets);
      require(qk_offsets[g.nlocal]==std::size_t(before_qk)+s.collide->nattempt_one,
              "QK total row capacity differs from N0 + actual nattempt");
      command(s,"collide_modify remain no");s.init();
      sort(s);validate(s,"QK remain=no rectangular fallback",false);verify_custom(s,custom);
      command(s,"collide_modify remain yes scheme mcf");s.init();
      sort(s);validate(s,"QK MCF rectangular fallback",false);verify_custom(s,custom);
      command(s,"collide_modify scheme ntc");s.init();
      sort(s);validate(s,"QK returns to compact sort",true);verify_custom(s,custom);
      command(s,"react none");
      s.init();
      sort(s);validate(s,"QK to NR CSR",true);verify_custom(s,custom);
      command(s,"global particle/reorder 0");
      distribute(s,true);sort(s);
      command(s,"adapt_grid all refine particle 20 5");
      require(g.nlocal>realcells,"adaptation did not grow grid");
      sort(s);validate(s,"G grows through actual adaptation",true);verify_custom(s,custom);
    }
  } catch(const std::exception&e) {std::cerr<<"FAIL "<<e.what()<<'\n';result=1;}
  sparta_kokkos_finalize();MPI_Finalize();return result;
}
