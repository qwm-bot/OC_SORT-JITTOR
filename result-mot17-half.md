```bash
(ocsort) D:\OC_SORT_JITTOR>python tools\run_ocsort.py ^
More?     -f exps\example\mot\yolox_x_ablation.py ^
More?     -c pretrained\bytetrack_ablation.pth.tar ^
More?     -b 1 -d 0 ^
More?     --expn ocsort_mot17_half
[i 0219 16:10:15.110596 24 lock.py:85] Create lock file:C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\jittor.lock
[i 0219 16:10:15.118418 24 install_msvc.py:8] Installing MSVC...
Downloading https://cg.cs.tsinghua.edu.cn/jittor/assets/msvc.zip to C:\Users\曲文萌\.cache\jittor\msvc\msvc.zip
53.3MB [00:10, 5.54MB/s]
[i 0219 16:10:26.369647 24 compiler.py:956] Jittor(1.3.10.0) src: d:\miniconda3\envs\ocsort\lib\site-packages\jittor
[i 0219 16:10:26.549713 24 compiler.py:957] cl at C:\Users\曲文萌\.cache\jittor\msvc\VC\_\_\_\_\_\bin\cl.exe(19.29.30133)
[i 0219 16:10:26.550734 24 compiler.py:958] cache_path: C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default
[i 0219 16:10:26.636120 24 install_cuda.py:96] cuda_driver_version: [13, 0, 0]
Downloading https://cg.cs.tsinghua.edu.cn/jittor/assets/cuda11.2_cudnn8_win.zip to C:\Users\曲文萌\.cache\jittor\jtcuda\cuda11.2_cudnn8_win.zip
1.85GB [05:09, 6.42MB/s]
[i 0219 16:15:56.796544 24 __init__.py:412] Found C:\Users\曲文萌\.cache\jittor\jtcuda\cuda11.2_cudnn8_win\bin\nvcc.exe(11.2.67) at C:\Users\曲文萌\.cache\jittor\jtcuda\cuda11.2_cudnn8_win\bin\nvcc.exe.
[i 0219 16:15:57.717746 24 __init__.py:412] Found gdb(10.2) at C:\TDM-GCC-64\bin\gdb.EXE.
[i 0219 16:15:57.967877 24 __init__.py:412] Found addr2line(2.36.1) at C:\TDM-GCC-64\bin\addr2line.EXE.
[i 0219 16:15:58.046498 24 compiler.py:1013] cuda key:cu11.2.67
[i 0219 16:15:58.047497 24 compiler.py:34] Create cache dir: C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67
[i 0219 16:15:58.048505 24 compiler.py:34] Create cache dir: C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\jit
[i 0219 16:15:58.049497 24 compiler.py:34] Create cache dir: C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\obj_files
[i 0219 16:15:58.050069 24 compiler.py:34] Create cache dir: C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\gen
[i 0219 16:15:58.051074 24 compiler.py:34] Create cache dir: C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\tmp
[i 0219 16:15:58.052074 24 compiler.py:34] Create cache dir: C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\checkpoints
[i 0219 16:15:58.054076 24 __init__.py:227] Total mem: 15.69GB, using 5 procs for compiling.
Compiling jit_utils_core(5/5) used: 2.482s eta: 0.000s
data.cc
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(418): warning C4273: 'jittor::tflag_count': inconsistent dll linkage
d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src\node.h(88): note: see previous definition of 'tflag_count'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(418): warning C4273: 'jittor::nt': inconsistent dll linkage
d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src\node.h(18): note: see previous definition of 'nt'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(419): warning C4273: 'jittor::lived_nodes': inconsistent dll linkage
d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src\node.h(15): note: see previous definition of 'lived_nodes'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(419): warning C4273: 'jittor::lived_nodes_id': inconsistent dll linkage
d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src\node.h(16): note: see previous definition of 'lived_nodes_id'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(419): warning C4273: 'jittor::total_node': inconsistent dll linkage
d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src\node.h(17): note: see previous definition of 'total_node'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(419): warning C4273: 'jittor::free_buffer': inconsistent dll linkage
d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src\node.h(19): note: see previous definition of 'free_buffer'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(421): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(421): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(421): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(421): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(421): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(421): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(422): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(422): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(422): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(422): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(423): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(423): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(426): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(426): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(426): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(426): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(427): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(427): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(439): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(439): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(441): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(441): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(443): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(443): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(445): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(445): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(446): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(446): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(455): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(455): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(457): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(457): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(457): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(457): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(458): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(458): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(458): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(458): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(459): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(459): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(460): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(460): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(460): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(460): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(462): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(462): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(464): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(464): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(465): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(465): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(466): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(466): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(467): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(467): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(468): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(468): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(469): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(469): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(470): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(470): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(473): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(473): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(474): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(474): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(474): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(474): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(479): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(479): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(480): error C2440: 'type cast': cannot convert from 'void (__cdecl jittor::Node::* )(void)' to 'void (__cdecl *)(jittor::Node *)'
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(480): note: There is no context in which this conversion is possible
C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc(558): warning C4551: function call missing argument list
Traceback (most recent call last):
  File "tools\run_ocsort.py", line 3, in <module>
    import jittor as jt
  File "D:\miniconda3\envs\ocsort\lib\site-packages\jittor\__init__.py", line 18, in <module>        
    from . import compiler
  File "D:\miniconda3\envs\ocsort\lib\site-packages\jittor\compiler.py", line 1363, in <module>      
    run_cmd(fix_cl_flags(f"\"{cc_path}\" {dflags} -include \"{vdp}\" \"{data_s_path}\" -c -o \"{data_o_path}\""))
  File "D:\miniconda3\envs\ocsort\lib\site-packages\jittor_utils\__init__.py", line 188, in run_cmd  
    raise Exception(err_msg)
Exception: Run cmd failed: "C:\Users\曲文萌\.cache\jittor\msvc\VC\_\_\_\_\_\bin\cl.exe"    -std:c++17         -EHa -MD -utf-8  -nologo -I"C:\Users\曲文萌\.cache\jittor\msvc\VC\include" -I"C:\Users\曲文 萌\.cache\jittor\msvc\win10_kits\include\ucrt" -I"C:\Users\曲文萌\.cache\jittor\msvc\win10_kits\include\shared" -I"C:\Users\曲文萌\.cache\jittor\msvc\win10_kits\include\um" -DNOMINMAX   -I"d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src"  -I"d:\miniconda3\envs\ocsort\lib\site-packages\jittor\extern" -I"d:\miniconda3\envs\ocsort\include" -DHAS_CUDA -DIS_CUDA -I"C:\Users\曲文萌\.cache\jittor\jtcuda\cuda11.2_cudnn8_win\include" -I"d:\miniconda3\envs\ocsort\lib\site-packages\jittor\extern\cuda\inc"   -I"C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67"  -O2  -FI "d:\miniconda3\envs\ocsort\lib\site-packages\jittor\src\utils\vdp" "C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.cc" -c -Fo: "C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67\data.obj" -link -LIBPATH:"d:\miniconda3\envs\ocsort\libs" python38.lib -LIBPATH:"C:\Users\曲文萌\.cache\jittor\msvc\VC\lib" -LIBPATH:"C:\Users\曲文萌\.cache\jittor\msvc\win10_kits\lib\um\x64" -LIBPATH:"C:\Users\曲文萌\.cache\jittor\msvc\win10_kits\lib\ucrt\x64" cudart.lib -LIBPATH:"C:\Users\曲文萌\.cache\jittor\jtcuda\cuda11.2_cudnn8_win\lib\x64" -LIBPATH:"C:\Users\曲文萌\.cache\jittor\jtcuda\cuda11.2_cudnn8_win\bin" -LIBPATH:"C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default\cu11.2.67" -LIBPATH:"C:\Users\曲文萌\.cache\jittor\jt1.3.10\cl\py3.8.20\Windows-10-10.xbf\13thGenIntelRCx00\4ffb\default"
```
![alt text](image.png)
```bash
(jittor_env) myunix@DESKTOP-KCUKG39:~/OC_SORT_JITTOR$  python tools/run_ocsort.py \
    -f exps/example/mot/yolox_x_ablation.py \
    -c pretrained/bytetrack_ablation.pth.tar \
    -b 1 -d 0 \
    --expn ocsort_mot17_half
[i 0221 10:27:55.862374 28 compiler.py:956] Jittor(1.3.10.0) src: /home/myunix/OC_SORT_JITTOR/jittor_env/lib/python3.10/site-packages/jittor
[i 0221 10:27:55.893588 28 compiler.py:957] g++ at /usr/bin/g++(11.4.0)
[i 0221 10:27:55.893640 28 compiler.py:958] cache_path: /home/myunix/.cache/jittor/jt1.3.10/g++11.4.0/py3.10.12/Linux-6.6.87.2x1f/13thGenIntelRCx00/098a/default
[i 0221 10:27:57.489072 28 install_cuda.py:96] cuda_driver_version: [13, 0]
[i 0221 10:27:57.489303 28 install_cuda.py:84] restart /home/myunix/OC_SORT_JITTOR/jittor_env/bin/python ['tools/run_ocsort.py', '-f', 'exps/example/mot/yolox_x_ablation.py', '-c', 'pretrained/bytetrack_ablation.pth.tar', '-b', '1', '-d', '0', '--expn', 'ocsort_mot17_half']
[i 0221 10:27:57.655126 88 compiler.py:956] Jittor(1.3.10.0) src: /home/myunix/OC_SORT_JITTOR/jittor_env/lib/python3.10/site-packages/jittor
[i 0221 10:27:57.690499 88 compiler.py:957] g++ at /usr/bin/g++(11.4.0)
[i 0221 10:27:57.690551 88 compiler.py:958] cache_path: /home/myunix/.cache/jittor/jt1.3.10/g++11.4.0/py3.10.12/Linux-6.6.87.2x1f/13thGenIntelRCx00/098a/default
[i 0221 10:27:57.818402 88 install_cuda.py:96] cuda_driver_version: [13, 0]
[i 0221 10:27:57.849652 88 __init__.py:412] Found /home/myunix/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc(12.2.140) at /home/myunix/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc.
[i 0221 10:27:57.974023 88 __init__.py:412] Found gdb(22.04.2) at /usr/bin/gdb.
[i 0221 10:27:58.012489 88 __init__.py:412] Found addr2line(2.38) at /usr/bin/addr2line.
[i 0221 10:27:58.195636 88 compiler.py:1013] cuda key:cu12.2.140
[i 0221 10:27:58.873160 88 __init__.py:227] Total mem: 7.76GB, using 2 procs for compiling.
[i 0221 10:27:58.940808 88 jit_compiler.cc:28] Load cc_path: /usr/bin/g++
[i 0221 10:27:59.518825 88 init.cc:63] Found cuda archs: [89,]
[i 0221 10:28:00.276613 88 cuda_flags.cc:55] CUDA enabled.
2026-02-21 10:28:00 | INFO     | __main__:192 - Args: Namespace(expn='ocsort_mot17_half', name=None, dist_backend='nccl', output_dir='evaldata/trackers/mot_challenge', dist_url=None, batch_size=1, devices=0, local_rank=0, num_machines=1, machine_rank=0, exp_file='exps/example/mot/yolox_x_ablation.py', fp16=False, fuse=False, trt=False, test=False, speed=False, opts=[], ckpt='pretrained/bytetrack_ablation.pth.tar', conf=0.1, nms=0.7, tsize=None, seed=None, track_thresh=0.6, iou_thresh=0.3, min_hits=3, inertia=0.2, deltat=3, track_buffer=30, match_thresh=0.9, min_box_area=100, gt_type='_val_half', mot20=False, public=False, asso='iou', use_byte=False, raw_results_path='exps/permatrack_kitti_test/', out_path=None, dataset='mot', hp=False, demo_type='image', path='./videos/demo.mp4', camid=0, save_result=False, aspect_ratio_thresh=1.6, device='gpu')
2026-02-21 10:28:00 | INFO     | __main__:204 - Model Summary: Params: 99.10M
2026-02-21 10:28:00 | INFO     | yolox.data.datasets.mot:30 - loading annotations into memory...
2026-02-21 10:28:00 | INFO     | yolox.data.datasets.mot:30 - Done (t=0.15s)
2026-02-21 10:28:00 | INFO     | pycocotools.coco:86 - creating index...
2026-02-21 10:28:00 | INFO     | pycocotools.coco:86 - index created!
2026-02-21 10:28:00 | INFO     | __main__:237 - loading checkpoint: pretrained/bytetrack_ablation.pth.tar
2026-02-21 10:28:00 | INFO     | __main__:39 - Loading checkpoint: pretrained/bytetrack_ablation.pth.tar
2026-02-21 10:28:01 | INFO     | __main__:91 - Converting checkpoint state_dict to Jittor format...
2026-02-21 10:28:01 | INFO     | __main__:112 - Successfully loaded checkpoint using load_state_dict()
2026-02-21 10:28:01 | INFO     | __main__:240 - loaded checkpoint done.
 11%|#1        | 299/2652 [01:15<12:18,  3.19it/s]2026-02-21 10:29:17 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-02-FRCNN.txt
 31%|###1      | 823/2652 [03:17<07:07,  4.27it/s]2026-02-21 10:31:19 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-04-FRCNN.txt
 47%|####6     | 1241/2652 [04:28<03:58,  5.92it/s]2026-02-21 10:32:30 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-05-FRCNN.txt
 57%|#####6    | 1503/2652 [05:23<05:18,  3.61it/s]2026-02-21 10:33:25 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-09-FRCNN.txt
 69%|######8   | 1829/2652 [06:34<02:33,  5.36it/s]2026-02-21 10:34:35 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-10-FRCNN.txt
 86%|########5 | 2278/2652 [08:00<01:18,  4.78it/s]2026-02-21 10:36:02 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-11-FRCNN.txt
100%|##########| 2652/2652 [09:18<00:00,  5.48it/s]2026-02-21 10:37:19 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-13-FRCNN.txt
100%|##########| 2652/2652 [09:18<00:00,  4.75it/s]
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-02-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-04-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-05-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-09-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-10-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-11-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-13-FRCNN_detections.txt
Have written the detection results.
2026-02-21 10:37:20 | INFO     | yolox.evaluators.mot_evaluator:537 - Evaluate in main process...
2026-02-21 10:37:23 | INFO     | yolox.evaluators.mot_evaluator:566 - Loading and preparing results...
2026-02-21 10:37:23 | INFO     | yolox.evaluators.mot_evaluator:566 - DONE (t=0.26s)
2026-02-21 10:37:23 | INFO     | pycocotools.coco:367 - creating index...
2026-02-21 10:37:23 | INFO     | pycocotools.coco:367 - index created!
2026-02-21 10:37:23 | INFO     | yolox.evaluators.mot_evaluator:577 - Running per image evaluation...
2026-02-21 10:37:23 | INFO     | yolox.evaluators.mot_evaluator:577 - Evaluate annotation type *bbox*
2026-02-21 10:37:37 | INFO     | yolox.evaluators.mot_evaluator:577 - DONE (t=13.34s).
2026-02-21 10:37:37 | INFO     | yolox.evaluators.mot_evaluator:578 - Accumulating evaluation results...
2026-02-21 10:37:37 | INFO     | yolox.evaluators.mot_evaluator:578 - DONE (t=0.41s).
gt_type _val_half
2026-02-21 10:37:37 | INFO     | __main__:271 - 
Average forward time: 117.97 ms, Average track time: 18.60 ms, Average inference time: 136.57 ms
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.611
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.866
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.697
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.197
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.530
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.722
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.043
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.329
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.653
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.251
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.586
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.759

gt_files []
2026-02-21 10:37:37 | INFO     | __main__:285 - Found 0 groundtruths and 14 test files.
2026-02-21 10:37:37 | INFO     | __main__:286 - Available LAP solvers ['scipy']
2026-02-21 10:37:37 | INFO     | __main__:287 - Default LAP solver 'lap'
2026-02-21 10:37:37 | INFO     | __main__:288 - Loading files.
2026-02-21 10:37:37 | WARNING  | __main__:139 - No ground truth for MOT17-04-FRCNN, skipping.
2026-02-21 10:37:37 | WARNING  | __main__:139 - No ground truth for MOT17-09-FRCNN, skipping.
2026-02-21 10:37:37 | WARNING  | __main__:139 - No ground truth for MOT17-05-FRCNN, skipping.
2026-02-21 10:37:37 | WARNING  | __main__:139 - No ground truth for MOT17-11-FRCNN, skipping.
2026-02-21 10:37:37 | WARNING  | __main__:139 - No ground truth for MOT17-02-FRCNN, skipping.
2026-02-21 10:37:37 | WARNING  | __main__:139 - No ground truth for MOT17-13-FRCNN, skipping.
2026-02-21 10:37:37 | WARNING  | __main__:139 - No ground truth for MOT17-10-FRCNN, skipping.
2026-02-21 10:37:37 | INFO     | __main__:296 - Running metrics
        Rcll Prcn GT  MT  PT  ML  FP  FN IDs  FM MOTA MOTP num_objects
OVERALL  NaN  NaN  0 NaN NaN NaN NaN NaN NaN NaN  NaN  NaN           0
        IDF1 IDP IDR Rcll Prcn GT MT PT ML FP FN IDs  FM MOTA MOTP IDt IDa IDm num_objects
OVERALL  NaN NaN NaN  NaN  NaN  0  0  0  0  0  0   0   0  NaN  NaN   0   0   0           0
2026-02-21 10:37:37 | INFO     | __main__:318 - Completed
```
```bash
               Rcll  Prcn  GT   MT   PT     ML    FP     FN  IDs   FM   MOTA  MOTP num_objects
MOT17-04-FRCNN 0.0%  0.0%  69 0.0% 0.0% 100.0%  0.1% 100.0% 0.0% 0.0%  -0.1%   NaN       24178
MOT17-09-FRCNN 1.5% 60.6%  22 0.0% 4.5%  95.5%  1.0%  98.5% 0.0% 0.1%   0.5% 0.342        2879
MOT17-05-FRCNN 0.7%  6.5%  71 0.0% 1.4%  98.6% 10.8%  99.3% 0.0% 0.1% -10.0% 0.438        3357
MOT17-11-FRCNN 1.5% 35.7%  44 0.0% 0.0% 100.0%  2.6%  98.5% 0.0% 0.0%  -1.2% 0.412        4517
MOT17-02-FRCNN 0.1% 27.4%  62 0.0% 1.6%  98.4%  0.4%  99.9% 0.0% 0.0%  -0.2% 0.447       12571
MOT17-13-FRCNN 0.0%   NaN  44 0.0% 0.0% 100.0%  0.0% 100.0% 0.0% 0.0%   0.0%   NaN        3156
MOT17-10-FRCNN 0.3% 22.1%  36 0.0% 0.0% 100.0%  1.1%  99.7% 0.0% 0.0%  -0.8% 0.385        5923
OVERALL        0.3% 21.0% 348 0.0% 0.9%  99.1%  1.1%  99.7% 0.0% 0.0%  -0.8%   NaN       56581
               IDF1   IDP  IDR Rcll  Prcn  GT MT PT  ML  FP    FN IDs  FM   MOTA  MOTP IDt IDa IDm num_objects
MOT17-04-FRCNN 0.0%  0.0% 0.0% 0.0%  0.0%  69  0  0  69  18 24178   0   0  -0.1%   NaN   0   0   0       24178
MOT17-09-FRCNN 2.2% 45.1% 1.1% 1.5% 60.6%  22  0  1  21  28  2836   0   3   0.5% 0.342   1   0   1        2879
MOT17-05-FRCNN 1.1%  5.2% 0.6% 0.7%  6.5%  71  0  1  70 361  3332   0   2 -10.0% 0.438   2   0   2        3357
MOT17-11-FRCNN 2.8% 35.1% 1.4% 1.5% 35.7%  44  0  0  44 119  4451   1   2  -1.2% 0.412   1   1   1        4517
MOT17-02-FRCNN 0.3% 27.4% 0.1% 0.1% 27.4%  62  0  1  61  45 12554   0   1  -0.2% 0.447   0   0   0       12571
MOT17-13-FRCNN 0.0%   NaN 0.0% 0.0%   NaN  44  0  0  44   0  3156   0   0   0.0%   NaN   0   0   0        3156
MOT17-10-FRCNN 0.6% 22.1% 0.3% 0.3% 22.1%  36  0  0  36  67  5904   0   1  -0.8% 0.385   0   0   0        5923
OVERALL        0.5% 18.9% 0.3% 0.3% 21.0% 348  0  3 345 638 56411   1   9  -0.8%   NaN   4   1   4       56581
2026-02-21 12:01:46 | INFO     | __main__:355 - Completed
```
最终的结果
```bash
(jittor_env) myunix@DESKTOP-KCUKG39:~/OC_SORT_JITTOR$  python tools/run_ocsort.py \
    -f exps/example/mot/yolox_x_ablation.py \
    -c pretrained/bytetrack_ablation.pth.tar \
    -b 1 -d 0 \
    --expn ocsort_mot17_half
[i 0221 14:55:57.347884 48 compiler.py:956] Jittor(1.3.10.0) src: /home/myunix/OC_SORT_JITTOR/jittor_env/lib/python3.10/site-packages/jittor
[i 0221 14:55:57.377947 48 compiler.py:957] g++ at /usr/bin/g++(11.4.0)
[i 0221 14:55:57.377999 48 compiler.py:958] cache_path: /home/myunix/.cache/jittor/jt1.3.10/g++11.4.0/py3.10.12/Linux-6.6.87.2x1f/13thGenIntelRCx00/098a/default
[i 0221 14:55:59.054653 48 install_cuda.py:96] cuda_driver_version: [13, 0]
[i 0221 14:55:59.054892 48 install_cuda.py:84] restart /home/myunix/OC_SORT_JITTOR/jittor_env/bin/python ['tools/run_ocsort.py', '-f', 'exps/example/mot/yolox_x_ablation.py', '-c', 'pretrained/bytetrack_ablation.pth.tar', '-b', '1', '-d', '0', '--expn', 'ocsort_mot17_half']
[i 0221 14:55:59.261469 56 compiler.py:956] Jittor(1.3.10.0) src: /home/myunix/OC_SORT_JITTOR/jittor_env/lib/python3.10/site-packages/jittor
[i 0221 14:55:59.290682 56 compiler.py:957] g++ at /usr/bin/g++(11.4.0)
[i 0221 14:55:59.290736 56 compiler.py:958] cache_path: /home/myunix/.cache/jittor/jt1.3.10/g++11.4.0/py3.10.12/Linux-6.6.87.2x1f/13thGenIntelRCx00/098a/default
[i 0221 14:55:59.902002 56 install_cuda.py:96] cuda_driver_version: [13, 0]
[i 0221 14:55:59.992053 56 __init__.py:412] Found /home/myunix/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc(12.2.140) at /home/myunix/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc.
[i 0221 14:56:00.200194 56 __init__.py:412] Found gdb(22.04.2) at /usr/bin/gdb.
[i 0221 14:56:00.309299 56 __init__.py:412] Found addr2line(2.38) at /usr/bin/addr2line.
[i 0221 14:56:00.579589 56 compiler.py:1013] cuda key:cu12.2.140
[i 0221 14:56:01.729026 56 __init__.py:227] Total mem: 7.76GB, using 2 procs for compiling.
[i 0221 14:56:01.869377 56 jit_compiler.cc:28] Load cc_path: /usr/bin/g++
[i 0221 14:56:02.545430 56 init.cc:63] Found cuda archs: [89,]
[i 0221 14:56:04.593094 56 cuda_flags.cc:55] CUDA enabled.
2026-02-21 14:56:04 | INFO     | __main__:230 - Args: Namespace(expn='ocsort_mot17_half', name=None, dist_backend='nccl', output_dir='evaldata/trackers/mot_challenge', dist_url=None, batch_size=1, devices=0, local_rank=0, num_machines=1, machine_rank=0, exp_file='exps/example/mot/yolox_x_ablation.py', fp16=False, fuse=False, trt=False, test=False, speed=False, opts=[], ckpt='pretrained/bytetrack_ablation.pth.tar', conf=0.1, nms=0.7, tsize=None, seed=None, track_thresh=0.6, iou_thresh=0.3, min_hits=3, inertia=0.2, deltat=3, track_buffer=30, match_thresh=0.9, min_box_area=100, gt_type='_val_half', mot20=False, public=False, asso='iou', use_byte=False, raw_results_path='exps/permatrack_kitti_test/', out_path=None, dataset='mot', hp=False, demo_type='image', path='./videos/demo.mp4', camid=0, save_result=False, aspect_ratio_thresh=1.6, device='gpu')
2026-02-21 14:56:04 | INFO     | __main__:242 - Model Summary: Params: 99.10M
2026-02-21 14:56:04 | INFO     | yolox.data.datasets.mot:30 - loading annotations into memory...
2026-02-21 14:56:04 | INFO     | yolox.data.datasets.mot:30 - Done (t=0.21s)
2026-02-21 14:56:04 | INFO     | pycocotools.coco:86 - creating index...
2026-02-21 14:56:04 | INFO     | pycocotools.coco:86 - index created!
2026-02-21 14:56:04 | INFO     | __main__:275 - loading checkpoint: pretrained/bytetrack_ablation.pth.tar
2026-02-21 14:56:04 | INFO     | __main__:40 - Loading checkpoint: pretrained/bytetrack_ablation.pth.tar
2026-02-21 14:56:05 | INFO     | __main__:92 - Converting checkpoint state_dict to Jittor format...
2026-02-21 14:56:06 | INFO     | __main__:113 - Successfully loaded checkpoint using load_state_dict()
  0%|          | 0/2652 [00:00<?, ?it/s]2026-02-21 14:56:06 | INFO     | __main__:278 - loaded checkpoint done.
 11%|#1        | 299/2652 [01:01<07:34,  5.18it/s]2026-02-21 14:57:07 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-02-FRCNN.txt
 31%|###1      | 823/2652 [02:49<06:04,  5.01it/s]2026-02-21 14:58:55 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-04-FRCNN.txt
 47%|####6     | 1241/2652 [04:04<04:08,  5.67it/s]2026-02-21 15:00:11 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-05-FRCNN.txt
 57%|#####6    | 1503/2652 [04:57<03:46,  5.07it/s]2026-02-21 15:01:04 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-09-FRCNN.txt
 69%|######8   | 1829/2652 [06:01<02:36,  5.26it/s]2026-02-21 15:02:08 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-10-FRCNN.txt
 86%|########5 | 2278/2652 [07:30<01:12,  5.16it/s]2026-02-21 15:03:36 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-11-FRCNN.txt
100%|#########9| 2651/2652 [08:45<00:00,  4.99it/s]2026-02-21 15:04:51 | INFO     | utils.utils:42 - save results to evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-13-FRCNN.txt
100%|##########| 2652/2652 [08:45<00:00,  5.05it/s]
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-02-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-04-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-05-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-09-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-10-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-11-FRCNN_detections.txt
Have written the detection results.
Writing the detection results into evaldata/trackers/mot_challenge/MOT17-val/ocsort_mot17_half_results/data/MOT17-13-FRCNN_detections.txt
Have written the detection results.
2026-02-21 15:04:51 | INFO     | yolox.evaluators.mot_evaluator:540 - Evaluate in main process...
2026-02-21 15:04:52 | INFO     | yolox.evaluators.mot_evaluator:569 - Loading and preparing results...
2026-02-21 15:04:52 | INFO     | yolox.evaluators.mot_evaluator:569 - DONE (t=0.18s)
2026-02-21 15:04:52 | INFO     | pycocotools.coco:367 - creating index...
2026-02-21 15:04:52 | INFO     | pycocotools.coco:367 - index created!
2026-02-21 15:04:52 | INFO     | yolox.evaluators.mot_evaluator:580 - Running per image evaluation...
2026-02-21 15:04:52 | INFO     | yolox.evaluators.mot_evaluator:580 - Evaluate annotation type *bbox*
2026-02-21 15:05:06 | INFO     | yolox.evaluators.mot_evaluator:580 - DONE (t=13.69s).
2026-02-21 15:05:06 | INFO     | yolox.evaluators.mot_evaluator:581 - Accumulating evaluation results...
2026-02-21 15:05:06 | INFO     | yolox.evaluators.mot_evaluator:581 - DONE (t=0.44s).
gt_type _val_half
2026-02-21 15:05:06 | INFO     | __main__:309 - 
Average forward time: 111.15 ms, Average track time: 2.67 ms, Average inference time: 113.82 ms
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.611
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.866
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.697
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.197
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.530
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.722
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.043
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.329
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.653
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.251
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.586
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.759

2026-02-21 15:05:06 | INFO     | __main__:319 - Using YOLOX_DATADIR=/mnt/d/OC_SORT/OC_SORT/datasets
gt_files ['/mnt/d/OC_SORT/OC_SORT/datasets/mot/train/MOT17-02-FRCNN/gt/gt_val_half.txt', '/mnt/d/OC_SORT/OC_SORT/datasets/mot/train/MOT17-04-FRCNN/gt/gt_val_half.txt', '/mnt/d/OC_SORT/OC_SORT/datasets/mot/train/MOT17-05-FRCNN/gt/gt_val_half.txt', '/mnt/d/OC_SORT/OC_SORT/datasets/mot/train/MOT17-09-FRCNN/gt/gt_val_half.txt', '/mnt/d/OC_SORT/OC_SORT/datasets/mot/train/MOT17-10-FRCNN/gt/gt_val_half.txt', '/mnt/d/OC_SORT/OC_SORT/datasets/mot/train/MOT17-11-FRCNN/gt/gt_val_half.txt', '/mnt/d/OC_SORT/OC_SORT/datasets/mot/train/MOT17-13-FRCNN/gt/gt_val_half.txt']
2026-02-21 15:05:06 | INFO     | __main__:322 - Found 7 groundtruths and 7 test files.
2026-02-21 15:05:06 | INFO     | __main__:323 - Available LAP solvers ['lap', 'scipy']
2026-02-21 15:05:06 | INFO     | __main__:324 - Default LAP solver 'lap'
2026-02-21 15:05:06 | INFO     | __main__:325 - Loading files.
MOT17-04-FRCNN
2026-02-21 15:05:07 | INFO     | __main__:133 - Comparing MOT17-04-FRCNN...
MOT17-09-FRCNN
2026-02-21 15:05:08 | INFO     | __main__:133 - Comparing MOT17-09-FRCNN...
MOT17-05-FRCNN
2026-02-21 15:05:08 | INFO     | __main__:133 - Comparing MOT17-05-FRCNN...
MOT17-11-FRCNN
2026-02-21 15:05:08 | INFO     | __main__:133 - Comparing MOT17-11-FRCNN...
MOT17-02-FRCNN
2026-02-21 15:05:08 | INFO     | __main__:133 - Comparing MOT17-02-FRCNN...
MOT17-13-FRCNN
2026-02-21 15:05:08 | INFO     | __main__:133 - Comparing MOT17-13-FRCNN...
MOT17-10-FRCNN
2026-02-21 15:05:08 | INFO     | __main__:133 - Comparing MOT17-10-FRCNN...
2026-02-21 15:05:08 | INFO     | __main__:333 - Running metrics
                Rcll  Prcn  GT    MT    PT    ML   FP    FN  IDs   FM  MOTA  MOTP num_objects
MOT17-04-FRCNN 90.4% 96.8%  69 82.6% 14.5%  2.9% 3.0%  9.6% 0.1% 0.5% 87.3% 0.124       24178
MOT17-09-FRCNN 77.2% 99.9%  22 59.1% 36.4%  4.5% 0.1% 22.8% 0.2% 0.9% 76.9% 0.139        2879
MOT17-05-FRCNN 73.8% 98.0%  71 38.0% 43.7% 18.3% 1.5% 26.2% 0.6% 1.3% 71.8% 0.169        3357
MOT17-11-FRCNN 76.8% 92.4%  44 47.7% 27.3% 25.0% 6.3% 23.2% 0.2% 0.7% 70.2% 0.115        4517
MOT17-02-FRCNN 44.1% 93.7%  62 16.1% 48.4% 35.5% 3.0% 55.9% 0.5% 1.4% 40.6% 0.173       12571
MOT17-13-FRCNN 69.1% 99.0%  44 47.7% 31.8% 20.5% 0.7% 30.9% 1.5% 1.9% 66.9% 0.172        3156
MOT17-10-FRCNN 66.6% 97.7%  36 38.9% 41.7% 19.4% 1.5% 33.4% 0.5% 2.2% 64.6% 0.208        5923
OVERALL        73.7% 96.4% 348 46.8% 34.5% 18.7% 2.7% 26.3% 0.4% 1.0% 70.6% 0.144       56581
                IDF1   IDP   IDR  Rcll  Prcn  GT  MT  PT ML   FP    FN IDs   FM  MOTA  MOTP IDt IDa IDm num_objects
MOT17-04-FRCNN 89.7% 92.9% 86.8% 90.4% 96.8%  69  57  10  2  728  2309  34  125 87.3% 0.124  12  19   2       24178
MOT17-09-FRCNN 75.0% 86.1% 66.5% 77.2% 99.9%  22  13   8  1    3   657   6   27 76.9% 0.139   9   1   5        2879
MOT17-05-FRCNN 73.9% 86.0% 64.8% 73.8% 98.0%  71  27  31 13   50   878  20   44 71.8% 0.169  22   8  11        3357
MOT17-11-FRCNN 71.2% 78.4% 65.2% 76.8% 92.4%  44  21  12 11  285  1048  11   32 70.2% 0.115   5   8   2        4517
MOT17-02-FRCNN 45.9% 71.7% 33.8% 44.1% 93.7%  62  10  30 22  374  7028  68  174 40.6% 0.173  38  28   7       12571
MOT17-13-FRCNN 73.0% 88.8% 62.0% 69.1% 99.0%  44  21  14  9   21   975  48   59 66.9% 0.172  26  24   2        3156
MOT17-10-FRCNN 66.1% 81.6% 55.6% 66.6% 97.7%  36  14  15  7   91  1977  29  133 64.6% 0.208  12  19   2        5923
OVERALL        75.2% 86.7% 66.3% 73.7% 96.4% 348 163 120 65 1552 14872 216  594 70.6% 0.144 124 107  31       56581
2026-02-21 15:05:09 | INFO     | __main__:355 - Completed
```