#!/usr/bin/env python3
"""Kokkos CSR solver regressions; use --structure-build for C++ storage invariants."""
import argparse, hashlib, json, math, os, re, shlex, subprocess, tempfile, time
from pathlib import Path

SOURCE=Path(__file__).resolve().parents[3]
DATA=SOURCE/'examples/qk'

def make_case(name):
    if name in ['nr-consumers','nr-consumers-ave','nr-emit-growth','nr-emit-subsonic']:
        return make_consumer_case(name)
    qk=name.startswith('qk')
    style='subcell' if 'subcell' in name or 'switch' in name else ('nearcp 8' if 'nearcp' in name else 'random')
    tally='tally' in name
    n=20000 if tally else 8192
    grid='4 4 4' if tally else '8 8 8'
    fnum='1.0E7' if tally else '7.07043E5'
    lines=[
        'seed 12345','dimension 3','global gridcut 1.0e-5 comm/sort yes',
        'boundary rr rr rr','create_box 0 0.0001 0 0.0001 0 0.0001',
        f'create_grid {grid}',f'species {DATA}/air.species N2 N',
        'mixture air N2 N vstream 0 0 0 temp 20000',
        'mixture air N2 frac 1.0','mixture air N frac 0.0',
        'global nrho 7.07043E22',f'global fnum {fnum}',
        f'collide vss air {DATA}/air.vss',
        f'collide_modify vibrate discrete partners {style}',
        f'react qk {DATA}/air.tce' if qk else 'react none',
        f'create_particles air n {n} twopass',
        'compute temp temp','stats 10','stats_style step cpu np nattempt ncoll nreact c_temp',
        'timestep 7.0E-9']
    if 'custom' in name:
        lines += ['custom particle create tag int 0','variable tag particle id',
                  'custom particle set tag v_tag air NULL','global particle/reorder 1']
    elif 'reorder' in name:
        lines += ['global particle/reorder 1']
    if tally:
        lines += ['compute events gas/collision/tally all all id/cell id1 id2',
                  'dump events tally all 1 events.dump c_events[*]', 'run 4']
    else:
        lines += ['run 20','run 80']
    if 'switch' in name:
        lines += [f'react qk {DATA}/air.tce','run 12','react none','run 12']
    if 'custom' in name:
        lines += ['dump final particle all 1 particles.dump id type x y z vx vy vz p_tag','run 1']
    return '\n'.join(lines)+'\n'

def make_consumer_case(name):
    emit='emit' in name
    subsonic='subsonic' in name
    lines=['seed 12345','dimension 3','global gridcut 1.0e-5 comm/sort yes',
           'boundary or rr rr' if emit else 'boundary rr rr rr',
           'create_box 0 0.0001 0 0.0001 0 0.0001','create_grid 8 8 8',
           f'species {DATA}/air.species N2 N',
           'mixture air N2 N vstream 200 0 0 temp 20000',
           'mixture air N2 frac 1.0','mixture air N frac 0.0',
           'global nrho 7.07043E22 fnum 1.0E5 particle/reorder 3',
           f'collide vss air {DATA}/air.vss',
           'collide_modify vibrate discrete partners subcell','react none',
           f'create_particles air n {1024 if emit else 8192} twopass',
           'compute temp temp','compute cells grid all air n u v w temp trot tvib',
           'compute thermal thermal/grid all air temp',
           'compute heat eflux/grid all air heatx heaty heatz',
           'compute momentum pflux/grid all air momxx momyy momzz momxy momyz momxz',
           'compute sonine sonine/grid all air a x 2 b xy 2',
           'compute vib tvib/grid all air',
           'dump grid grid all 10 grid.dump id c_cells[*] c_thermal[1] c_heat[*] c_momentum[*] c_sonine[*] c_vib[*]',
           'stats 10','stats_style step cpu np nattempt ncoll nreact c_temp',
           'timestep 7.0E-10' if emit else 'timestep 7.0E-9']
    if emit:
        lines += ['fix inlet emit/face air xlo subsonic 2000 20000 twopass' if subsonic
                  else 'fix inlet emit/face air xlo n 100 perspecies no twopass']
    else:
        lines += ['fix thermostat temp/rescale 3 20000 12000'+(' ave yes' if name.endswith('ave') else '')]
    return '\n'.join(lines+['run 20','run 80'])+'\n'

CASES=['nr-random','nr-nearcp','nr-subcell','nr-random-reorder',
       'nr-subcell-custom','qk-random','qk-nearcp','qk-subcell','qk-subcell-custom',
       'nr-subcell-switch','nr-subcell-tally','qk-subcell-tally']

def parse(screen):
    loops=[]
    for chunk in screen.split('Loop time of ')[1:]:
        total,procs,steps=re.match(r'(\S+) on (\d+) procs for (\d+) steps',chunk).groups()
        sections={m[0]:float(m[1]) for m in re.findall(r'^(Move|Coll|Sort|Comm|Modify|Output) +\|\s*\S+\s*\|\s*(\S+)',chunk,re.M)}
        counts={m[0]:int(m[1]) for m in re.findall(r'^(Collide attempts|Collide occurs|Gas reactions)\s*= (\d+)',chunk,re.M)}
        loops.append(dict(total=float(total),steps=int(steps),sections=sections,counts=counts))
    stats=[]
    for line in screen.splitlines():
        p=line.split()
        if len(p)==7 and p[0].isdigit():
            try: stats.append([int(p[0]),int(p[2]),int(p[3]),int(p[4]),int(p[5]),float(p[6])])
            except ValueError: pass
    return dict(loops=loops,stats=stats)


CONSUMERS=['nr-consumers','nr-consumers-ave','nr-emit-growth','nr-emit-subsonic']

def frames(path,header):
    if not path.exists():return []
    lines=path.read_text().splitlines();out=[]
    for i,line in enumerate(lines):
        if line.startswith(header):
            end=i+1
            while end<len(lines) and not lines[end].startswith('ITEM:'):end+=1
            out.append((line.split()[2:],[r.split() for r in lines[i+1:end]]))
    return out

def checked_frames(path,kind):
    """Check frame metadata and row widths before validating dump values."""
    data=frames(path,'ITEM: '+kind)
    assert data,f'missing {kind.lower()} dump frames'
    lines=path.read_text().splitlines()
    steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP']
    counts=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: NUMBER OF '+kind]
    assert len(steps)==len(counts)==len(data),'dump frame metadata is incomplete'
    for count,(columns,rows) in zip(counts,data):
        assert count==len(rows),'dump row count differs from frame header'
        assert all(len(row)==len(columns) for row in rows),'dump row width differs from column header'
    return [(step,columns,rows) for step,(columns,rows) in zip(steps,data)]

def validate_run(name,metrics,folder):
    assert metrics['loops'] and metrics['stats'], 'missing run statistics'
    initial_n=1024 if 'emit' in name else (20000 if 'tally' in name else 8192)
    expected_steps=[4] if 'tally' in name else [20,80]
    chemistry=[name.startswith('qk')]*len(expected_steps)
    if 'switch' in name:
        expected_steps += [12,12]
        chemistry += [True,False]
    if 'custom' in name:
        expected_steps += [1]
        chemistry += [chemistry[-1]]
    assert [r['steps'] for r in metrics['loops']]==expected_steps,'missing or unexpected run segments'
    assert metrics['stats'][0][0]==0 and metrics['stats'][-1][0]==sum(expected_steps),'incorrect start or final timestep'
    assert metrics['stats'][0][1]==initial_n,'initial particle population differs from fixture'
    np_by_step={}
    for r in metrics['stats']:
        assert r[1]>=0 and r[5]>0 and all(math.isfinite(float(v)) for v in r),'invalid particle count or temperature'
        assert 0<=r[4]<=r[3]<=r[2],'invalid per-step event counts'
        assert r[0] not in np_by_step or np_by_step[r[0]]==r[1],'particle count changed at a run boundary'
        np_by_step[r[0]]=r[1]
    assert all(a[0]<=b[0] for a,b in zip(metrics['stats'],metrics['stats'][1:])),'statistics timestep moved backwards'
    step=0
    for loop,reacting in zip(metrics['loops'],chemistry):
        counts=loop['counts']
        assert all(k in counts for k in ('Collide attempts','Collide occurs','Gas reactions')),'missing cumulative event counts'
        attempts,collisions,reactions=(counts[k] for k in ('Collide attempts','Collide occurs','Gas reactions'))
        assert 0<=reactions<=collisions<=attempts,'invalid cumulative event counts'
        if not reacting:assert reactions==0,'reaction occurred during an NR run segment'
        end=step+loop['steps']
        assert step in np_by_step and end in np_by_step,'missing statistics at a run boundary'
        if 'emit' not in name:
            # Only N2 and N are defined. The active air.tce channels are
            # N2+N2 -> N+N+N2 and N2+N -> N+N+N; each adds one particle.
            assert np_by_step[end]-np_by_step[step]==reactions,'particle growth differs from dissociation count'
        step=end
    assert sum(r['counts']['Collide attempts'] for r in metrics['loops'])>0,'collision attempts were not exercised'
    assert sum(r['counts']['Collide occurs'] for r in metrics['loops'])>0,'accepted collisions were not exercised'
    if any(chemistry):
        assert sum(r['counts']['Gas reactions'] for r in metrics['loops'])>0,'QK reactions were not exercised'
    if name.startswith('nr') and 'emit' not in name and 'switch' not in name:
        assert len({r[1] for r in metrics['stats']})==1,'NR closed-box particle count changed'
    if 'emit' in name:assert metrics['stats'][-1][1]>metrics['stats'][0][1],'emission growth was not exercised'
    if 'custom' in name:
        pf=checked_frames(folder/'particles.dump','ATOMS')
        assert [step for step,_,_ in pf]==[sum(expected_steps)-1,sum(expected_steps)],'missing custom dump timestep'
        original_tags=None
        for step,columns,rows in pf:
            assert step in np_by_step and len(rows)==np_by_step[step],'particle dump row count differs from Np'
            assert all(math.isfinite(float(v)) for row in rows for v in row),'non-finite particle dump value'
            tags=[]
            for row in rows:
                pid=int(row[columns.index('id')]);tag=int(row[columns.index('p_tag')])
                assert tag==pid or (name.startswith('qk') and tag==0),'custom marker detached from particle ID'
                if tag:tags.append(tag)
            # These dissociation-only fixtures preserve every original particle;
            # only newly created particles receive a zero-valued custom marker.
            assert len(tags)==initial_n,'original particle markers were lost or copied to newborn particles'
            tags.sort()
            if original_tags is None:original_tags=tags
            else:assert tags==original_tags,'original custom marker population changed between dumps'
            species=[int(row[columns.index('type')]) for row in rows]
            assert all(t in (1,2) for t in species),'unexpected species in particle dump'
            assert sum(2 if t==1 else 1 for t in species)==2*initial_n,'nitrogen nuclei not conserved in particle dump'
    if name in CONSUMERS:
        gf=checked_frames(folder/'grid.dump','CELLS')
        # Sampling every ten steps; output count must equal corresponding Np.
        assert [step for step,_,_ in gf]==list(range(0,sum(expected_steps)+1,10)),'missing grid output timestep'
        for step,columns,rows in gf:
            assert len(rows)==512,'grid dump omitted or duplicated cells'
            assert len({row[columns.index('id')] for row in rows})==len(rows),'grid dump duplicated a cell ID'
            assert step in np_by_step,'missing statistics for grid output'
            j=columns.index('c_cells[1]')
            assert all(float(row[j])>=0 and float(row[j]).is_integer() for row in rows),'compute/grid particle count is not a nonnegative integer'
            assert round(sum(float(r[j]) for r in rows))==np_by_step[step],'compute/grid count does not sum to Np'
            assert all(math.isfinite(float(v)) for r in rows for v in r),'non-finite grid result'
    if 'tally' in name:
        tf=checked_frames(folder/'events.dump','TALLIES')
        assert [step for step,_,_ in tf]==list(range(sum(expected_steps)+1)),'missing tally output timestep'
        count=sum(len(rows) for _,_,rows in tf)
        assert count==sum(r['counts']['Collide occurs']-r['counts']['Gas reactions'] for r in metrics['loops']),'nonreacting collision tally rows lost or duplicated on retry'
        assert max(len(rows) for _,_,rows in tf)>4096,'tally overflow was not exercised'

def structure_test(build,source,work,gpu=False):
    build=build.resolve()
    cache=(build/'CMakeCache.txt').read_text()
    compiler=re.search(r'^CMAKE_CXX_COMPILER:[^=]+=(.*)$',cache,re.M)[1]
    build=build/'src'
    links=[p for p in (build/'CMakeFiles').glob('*/link.txt')
           if re.search(r'/main\.cpp\.o(?:\s|$)',p.read_text()) and '-o' in shlex.split(p.read_text())]
    assert len(links)==1,'expected one CMake solver executable link file'
    link=shlex.split(links[0].read_text())
    first=next(i for i,arg in enumerate(link) if arg.startswith('libsparta') and arg.endswith('.a'))
    target=Path(link[first]).name[3:-2]
    flags=(build/f'CMakeFiles/{target}.dir/flags.make').read_text()
    inc=shlex.split(re.search(r'^CXX_INCLUDES = (.*)$',flags,re.M)[1])
    cflags=shlex.split(re.search(r'^CXX_FLAGS = (.*)$',flags,re.M)[1])
    driver=Path(__file__).with_name('structure_driver.cpp')
    out=work/'structure-driver'
    prelink=[arg for arg in link[1:first] if arg.startswith('-Wl,')]
    cmd=[compiler,'-DKOKKOS_DEPENDENCE',*cflags,*inc,str(driver),'-o',str(out),*prelink,*link[first:]]
    result=subprocess.run(cmd,cwd=build,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (work/'structure-build.log').write_text(result.stdout)
    assert result.returncode==0,'structure driver compilation failed; see structure-build.log'
    result=subprocess.run([str(out),str(source)]+(['--gpu'] if gpu else []),cwd=work,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (work/'structure-results.txt').write_text(result.stdout)
    print(result.stdout,end='')
    assert result.returncode==0,'structure driver failed'

def main():
    global SOURCE,DATA
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--binary',required=True,type=Path)
    ap.add_argument('--baseline',type=Path)
    ap.add_argument('--source',type=Path,default=SOURCE)
    ap.add_argument('--work-dir',type=Path)
    ap.add_argument('--gpu',action='store_true')
    ap.add_argument('--cases',nargs='+',default=CASES+CONSUMERS)
    ap.add_argument('--structure-build',type=Path,help='matching CMake build directory; compile/link driver only')
    args=ap.parse_args();SOURCE=args.source.resolve();DATA=SOURCE/'examples/qk'
    work=args.work_dir.resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix='sparta-csr-regression-'))
    work.mkdir(parents=True,exist_ok=True)
    binaries={'candidate':args.binary.resolve()}
    if args.baseline:binaries={'baseline':args.baseline.resolve(),**binaries}
    reports=[];failures=[]
    for name in args.cases:
        observations={}
        for label,exe in binaries.items():
            folder=work/label/name;folder.mkdir(parents=True,exist_ok=True)
            (folder/'in.test').write_text(make_case(name))
            cmd=[str(exe),'-k','on']+(['g','1'] if args.gpu else [])+['-sf','kk','-pk','kokkos']+(['gpu/aware','no'] if args.gpu else [])+['react/retry','yes','-in','in.test','-log','run.log']
            env=dict(os.environ,OMP_NUM_THREADS='1');env.pop('DISPLAY',None)
            result=subprocess.run(cmd,cwd=folder,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
            (folder/'run.screen').write_text(result.stdout)
            metrics=parse(result.stdout);observations[label]=dict(status=result.returncode,**metrics)
            if result.returncode:
                if label=='baseline' and name=='nr-subcell-switch':continue
                failures.append(f'{label}/{name}: exit {result.returncode}')
                continue
            try:validate_run(name,metrics,folder)
            except (AssertionError,ValueError,IndexError) as e:failures.append(f'{label}/{name}: {e}')
        if args.baseline and not args.gpu:
            a=observations['baseline'];b=observations['candidate']
            if a['status']==0 and b['status']==0:
                if a['stats']!=b['stats']:failures.append(f'{name}: Serial statistics differ')
                if [r['counts'] for r in a['loops']]!=[r['counts'] for r in b['loops']]:failures.append(f'{name}: cumulative event counts differ')
                for file in ['particles.dump','grid.dump','events.dump']:
                    pa=work/'baseline'/name/file;pb=work/'candidate'/name/file
                    if pa.exists() and (not pb.exists() or pa.read_bytes()!=pb.read_bytes()):failures.append(f'{name}: {file} differs')
        reports.append(dict(case=name,runs=observations))
        print(f'{name}: candidate exit {observations["candidate"]["status"]}',flush=True)
    if args.structure_build:
        try:structure_test(args.structure_build,SOURCE,work,args.gpu)
        except (AssertionError,RuntimeError) as e:failures.append(str(e))
    report=dict(source=str(SOURCE),backend='CUDA' if args.gpu else 'Serial host',
                binaries={label:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for label,path in binaries.items()},
                results=reports,failures=failures)
    (work/'results.json').write_text(json.dumps(report,indent=2))
    print('Results:',work)
    for failure in failures:print('FAIL:',failure)
    raise SystemExit(bool(failures))

if __name__=='__main__':main()
