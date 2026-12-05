# uMLIP-Interactive: GUI for running simulations with universal machine learning interatomic potentials (uMLIPs)

uMLIP-Interactive is an online and local tool for uMLIP calculations: compute energies, geometry optimization, phonons, elastic constants, equation of state (EOS), molecular dynamics (MD) and nudged elastic band (NEB) with universal machine-learning interatomic potentials (foundation models such as MACE, UMA, Orb, SevenNet, MatterSim, GRACE, CHGNet, NequIP, Allegro, Nequix, UPET, DPA, ALIGNN-FF, Prophet, HyFF), without writing code. Try it online at https://umlip-interactive.streamlit.app.

Run or generate input script for basic molecular dynamics/static simulations:
- **Single-point energy**
- **Geometry optimization**
- **Elastic properties**  
- **Finite-temperature elastic properties** (with generated Python script)  
- **Birch-Murnaghan EOS**  
- **Phonons**
- **Genetic algorithm for finding energetically favorible atomic site configurations of substitutes/vacancies**
- **Basic MD simulations (NVE, NVT, NPT)** (in the interface, or with generated Python script for long runs)  
- **Nudge elastic band (NEB) calculations** (with generated Python script)  
- **Energy grid scan** (with generated Python script)
- **Additional post-processing scripts** (average powder diffraction pattern, average structure from .xyz trajectory)  

**Interactive interface for multiple input structure files** (POSCAR, CIF, LMP, XYZ with lattice) with a **machine learning MACE / CHGNet / Nequix / Allegro / NequIP / SevenNet / Orb-v3 / MatterSim / UPET / GRACE / UMA / DPA / ALIGNN-FF / Prophet / HyFF interatomic potentials**. It is also possible to generate standalone Python code with the set settings and run the simulations directly in your console. Simply put this script into a folder with your structures and start it. The application also supports **selective dynamics in POSCAR** files, preserving the set constraints for specific atoms.

🌐 For **online version** which can be used **to generate standalone python scripts** for selected calculations, please visit: **https://umlip-interactive.streamlit.app**  

### References
- If you like the app, 📖 **please cite** the following work: **[Lebeda, M., Drahokoupil, J., Mazáčová, V., & Vlčák, P. (2026). Revealing interstitial energetics in Ti-23Nb-0.7Ta-2Zr gum metal base alloy via universal machine learning interatomic potentials. Journal of Materials Research and Technology, 41, 6766–6774.](https://www.sciencedirect.com/science/article/pii/S2238785426004540)**  
- Please also 📖 cite the **[Atomic Simulation Environment (ASE)](https://iopscience.iop.org/article/10.1088/1361-648X/aa680e/meta?casa_token=ylmp7uEZ-BYAAAAA:SRe2v_QrxXhw5O0ZrwNP5yyNQ8HbaG5vcbvBK98BQ6aZIs-qJ6C_1gjYBQ552Y68eJhnK0vPOheT8-R2gyGlaxCsnhGs)** and 📖 the employed uMLIP (you can see the corresponding publications for each model in the right corner of the app).
- When using calculated phonons, please cite also **[Implementation strategies in phonopy and phono3py](https://iopscience.iop.org/article/10.1088/1361-648X/acd831/meta)**.  

### Tutorials
- 🎥 **Calculations within the interface [YouTube](https://youtu.be/xh98fQqKXaI?si=m0Hysd9dvZis0any)**.
- 🎥 **Using the standalone generated Python script for the calculations [YouTube](https://youtu.be/w6hmvzC2J-8?si=9BYWJuUg7pohL1sw)**.   
- 🎥 **Calculating phonons [YouTube](https://www.youtube.com/watch?v=XG3N1fjijfA)**.
- 🎥 **Running MD [YouTube](https://www.youtube.com/watch?v=dKhu1kIuGso)**.
- 🎥 **Using genetic algorithm to obtain candidates for the low-energy distributions of point defects in crystal structure [YouTube](https://youtu.be/SXUsAsatyRQ?si=3MKPwuyHk7AtLNeK)**.  

Make sure that before running the Python code, you activated the virtual Python environment with the installed necessary Python packages (Step 4 in the compilation manual below).


If you using the app, do not forgot from time to time to **update it with 'git pull' in the main folder** or download the newest **release**. I might be adding additional small features from time to time.   
If you have any request for improvements, additional features, or you spot a bug, please let me know: **lebedmi2@cvut.cz**  
Personal recommendation for the **maximum number of atoms** (for energies, geometry optimization) in a structure file: **below 1 000 - 10 000**. 

### Currently supported uMLIPs
- [MACE](https://github.com/ACEsuit/mace)  
  - incl. MACE-MDP (dipole moments & polarizabilities of organic molecules, needs mace-torch 0.3.17), MACE-POLAR-1 and [uMOF-MH / uMOF-POLAR](https://arxiv.org/abs/2608.28100), MACE fine-tuned for metal-organic frameworks (the POLAR models need `pip install graph-longrange==0.4.4`)
- [CHGNet](https://github.com/CederGroupHub/chgnet)  
- [SevenNet](https://github.com/MDIL-SNU/SevenNet)  
- [Orb-v3](https://github.com/orbital-materials/orb-models)  
- [MatterSim](https://github.com/microsoft/mattersim)
- [Nequix](https://github.com/atomicarchitects/nequix)
- [Allegro](https://github.com/mir-group/allegro)
- [NequIP](https://github.com/mir-group/nequip)
- [UPET](https://github.com/lab-cosmo/pet-mad)  
- [GRACE](https://github.com/ICAMS/grace-tensorpotential)
- [UMA (Meta FAIR)](https://github.com/facebookresearch/fairchem) — generated scripts only; weights are gated on Hugging Face, requires key
- [DPA (DeePMD-kit)](https://github.com/deepmodeling/deepmd-kit)
- [ALIGNN-FF](https://github.com/atomgptlab/alignn)
- [Prophet (Kairos Materials)](https://github.com/kairosmaterial/prophet)
- [HyFF (Tencent Hunyuan)](https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff) — materials (Mat-Pro/Flash, H–Pu) and molecular (OMol25, H–Bi, with charge/spin) models; runs with the eager engine in FP32, needs its own environment (Linux, Python ≥ 3.12)


---
![MACE GUI illustration](images/Mace-01.png)
---

![MACE GUI Console](images/Mace-02.png)
---

![MACE GUI Console](images/Mace-03.png)
---

### **Compile the app**  

If you are using Windows, please compile the app in WSL (if you do not have WSL, see how to install it first e.g. at: https://www.youtube.com/watch?v=zZf4YH4WiZo).

:warning: **Warning:**  The uMLIP-Interactive is currently tested with **Python 3.12**. Please download this version first. We noticed certain problems with Python 3.11 and Python 3.13 (Ubuntu 25.x natively has the 3.13 version). 

If you update the app, also consider to **update the installed packages**.  

**Compile the app:** Open your terminal console and write the following commands (the bold text):  
(Optional) Install Git:  
      **sudo apt update**  
      **sudo apt install git**    

Currently, certain u-MLIP does not share compatible versions of certain packages (Torch, ...) with each other. Depending on which u-MLIP you want to use, please choose one option: 
#### To run simulations with **MACE, CHGNet, Orb-v3**:

  1) Download updates and prerequisites (if you are using WSL, include also 'python3.12-dev'):  
     **sudo apt update**  
     **sudo apt install build-essential python3-venv**  
     Download the app code from GitHub (or download it manually without Git on the following link by clicking on 'Code' and 'Download ZIP', then extract the ZIP. With Git, it is automatically   extracted):  
      **git clone https://github.com/bracerino/mace-md-gui.git**
  3) Navigate to the downloaded project folder:  
      **cd mace-md-gui/**  
  4) Create a Python virtual environment to prevent possible conflicts between packages:  
      **python3 -m venv mace_env**
  5) Activate the Python virtual environment (before activating, make sure you are inside the mace-md-gui folder):  
      **source mace_env/bin/activate**  
  6) Install all the necessary Python packages:  
   **pip install -r requirements.txt** (with CUDA for calculations optionally on GPU. For no CUDA, uncomment the related cuequivariance packages in the requirements file. However, it is strongly recommended to keep them)  
  7) Run the app (always before running it, make sure to activate its Python virtual environment (Step 4a):  
      **streamlit run app.py**
  8) To update the application, write in the main folder:  
      **git pull**

#### To run simulations with **MatterSim** / **UPET** / **GRACE** / **Nequix** / **Allegro, NequIP** / **SevenNet** / **DPA** / **ALIGNN-FF** / **Prophet** / **HyFF** (please pay separated attention to GRACE):  
  1) Download updates and prerequisites:  
     **sudo apt update**  
     **sudo apt install -y python3-venv**  
     Download the app code from GitHub (or download it manually without Git on the following link by clicking on 'Code' and 'Download ZIP', then extract the ZIP. With Git, it is automatically   extracted):  
      **git clone https://github.com/bracerino/mace-md-gui.git**
  3) Navigate to the downloaded project folder:  
      **cd mace-md-gui/**  
  4) Create a Python virtual environment to prevent possible conflicts between packages:  
      **python3 -m venv mace_env_2**
  5) Activate the Python virtual environment (before activating, make sure you are inside the mace-md-gui folder):  
      **source mace_env_2/bin/activate**  
  6) Install all the necessary Python packages (for UPET, use requirements/requirements-upet.txt):  
   The per-model requirement files are in the **requirements/** folder (run the commands from the repository root; the main **requirements.txt** stays in the root):  
   **pip install -r requirements/requirements-mattersim.txt** (for MatterSim) or **pip install -r requirements/requirements-upet.txt** (for UPET)  or **pip install -r requirements/requirements-grace.txt && pip install torch==2.8.0** (for GRACE) or **pip install -r requirements/requirements-allegro.txt** (for Allegro / NequIP) or **pip install -r requirements/requirements-nequix.txt** (for Nequix in its own environment) or **pip install -r requirements/requirements-sevennet.txt** (for SevenNet in its own environment) or **pip install -r requirements/requirements-uma.txt** (for UMA / fairchem in its own environment — needs Python 3.11–3.13, and the weights are gated on Hugging Face, see the notes inside that file) or **pip install -r requirements/requirements-dpa.txt** (for DPA / DeePMD-kit) or **pip install -r requirements/requirements-alignn.txt** (for ALIGNN-FF in its own environment) or **pip install -r requirements/requirements-prophet.txt** (for Prophet in its own environment) or **pip install -r requirements/requirements-hyff.txt** (for HyFF in its own environment, Linux, Python ≥ 3.12)  
  7) Run the app (always before running it, make sure to activate its Python virtual environment (Step 4a):  
      **streamlit run app.py**
  8) To update the application, write in the main folder:  
      **git pull**


### **Workflow**


---

![MACE GUI Energies 1](images/Mace-3.png)

---

![MACE GUI Energies 2](images/Mace-4.png)

---

![MACE GUI Geometry optimization](images/Mace-5.png)

---

![MACE GUI Elastic properties](images/Mace-6.png)

---

![MACE GUI Phonons](images/app-4.png)

---

![MACE GUI Simulation time](images/Mace-8.png)
