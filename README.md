# Talk to look: Modulating spiking-based visual attention through keyword spotting on FPGA

<p align="center">
    <img width="7243" height="3431" alt="Talk to look architecture overview" src="https://github.com/user-attachments/assets/952a049c-c0fc-4b46-ae84-fd640c6a938d" />
</p>

> A bio-inspired system in which spoken directional keywords steer spiking visual attention[^1]. Keywords are recognized from the events of a neuromorphic auditory sensor[^2] by a graph neural network on an FPGA[^3][^4]. Following principles of human attention, each direction word shifts attention toward the indicated side[^5] until it lands on an object[^6], without prior knowledge of the object's location.

---

## Table of contents

- [Overview](#overview)
- [Key results](#key-results)
- [Video](#video)
- [1. Environment setup](#1-environment-setup)
- [2. Vision module: DAVIS346 event camera](#2-vision-module-davis346-event-camera)
- [3. Audio module: NAS and KWS on FPGA](#3-audio-module-nas-and-kws-on-fpga)
- [4. Running the system](#4-running-the-system)
- [Data](#data)
- [Team](#team)
- [Acknowledgements](#acknowledgements)

---

## Overview

Visual attention models for event cameras are driven by the scene alone. This system lets a spoken word steer them during operation: a directional keyword changes which part of the scene is attended, with event-based sensing in both modalities.

The pipeline has three modules:

- **Vision module:** a DAVIS346 event camera feeds the spiking visual attention model (sVA), a proto-object model in which von Mises orientation filters drive leaky integrate-and-fire (LIF) neurons, producing a bottom-up saliency map.
- **Audio module:** a neuromorphic auditory sensor (NAS) converts speech into events, which a graph neural network (KWS-GNN) classifies into directional keywords (up, down, left, right). Both run on an Opal Kelly XEM7310-A200 (Artix-7) FPGA, building on an end-to-end keyword spotting system.
- **Command modulation module:** following human attention, where direction words shift attention toward the indicated side and attention settles on objects, each accepted keyword moves the fovea in the commanded direction, while a multiplicative attention field (a Gaussian centered on the fovea) boosts the saliency around it. The shift ends when an object captures the fovea, and the attended location is the strongest point near the fovea.

## Key results

- **Keyword spotting on FPGA:** end-to-end latency of at most **62 µs** (sensor and network) and an estimated power of **0.483 W**.
- **SpeechEnergy:** a voice-range spiking version of the Google Speech Commands dataset (NAS tuned to 20 Hz–2.1 kHz) that reduces the mean event rate by **77%** and raises keyword spotting accuracy **from 90.38% to 91.44%**.
- **Attention steering:** without clutter, attention reached the nearest object in the commanded direction in **98.4–100%** of steps with written commands, and in **74.7–83.6%** with keywords recognized on the FPGA.

## Video

A [video](https://www.youtube.com/watch?v=M6YN-KH_aRg) presenting the paper, with demonstrations of the full system.

---

## 1. Environment setup

**a) Create the environment**

```bash
conda create -n kws_env python=3.10 -y
conda activate kws_env
```

**b) Install requirements**

```bash
pip install numpy opencv-python torch scipy scikit-image sinabs torchvision dv-processing pandas
```

---

## 2. Vision module: DAVIS346 event camera

Installing the requirements in [Section 1](#1-environment-setup) already sets up the library used to communicate with the camera. To explore the camera directly, install the [DV app](https://inivation.gitlab.io/dv/dv-docs/) or follow iniVation's tutorial.

### 2.1. Connect and verify

Plug the camera in via USB and check that it is detected:

```bash
lsusb
```

You should see something like:

```text
Bus 004 Device 002: ID 152a:841a Thesycon ... INI DAViS FX3
```

<details>
<summary><b>Troubleshooting</b> (nothing shows up, or a permission error on open)</summary>

<br>

If nothing appears, it is likely a USB or driver issue. If you hit a **permission error** when the script opens the camera, grant access to the device:

```bash
sudo chmod 666 /dev/bus/usb/$(lsusb | grep -i inivation | grep -o '[0-9]*:[0-9]*' | head -1 | tr ':' '/')
```

Or add yourself to the `plugdev` group **permanently** (log out and back in afterwards):

```bash
sudo usermod -aG plugdev $USER
```

</details>

---

## 3. Audio module: NAS and KWS on FPGA

Deployment on an **Opal Kelly XEM7310-A200 (Xilinx Artix-7)**. The FPGA sends keyword predictions to the PC every 10 ms; the PC groups them into batches of 25 (250 ms of audio), and each batch yields at most one keyword.

Below is an overview of the setup.

<img width="2658" height="984" alt="NAS and KWS-GNN overview" src="https://github.com/user-attachments/assets/80a0debb-2795-40e1-acc1-f70649310dff" />

### 3.1. Software: train and export the model

> **Goal:** produce a calibrated model checkpoint and export the quantized weights for hardware deployment.

> [!TIP]
> You can skip training entirely by requesting the pre-trained calibrated checkpoint and weight files from the authors. The model used in the paper is trained on SpeechEnergy.

**a) Clone the model repo and install dependencies**

```bash
git clone https://github.com/vision-agh/NAS-GNN-KWS.git
cd NAS-GNN-KWS/SW
pip install -r requirements.txt
python setup.py build_ext --inplace  # compile the C++ graph generator
```

**b) Train the model**

```bash
python train_kws.py
```

This runs float training followed by quantization-aware training (calibration). The best calibrated checkpoint is saved to `results/kws/<run_id>/best_model_calibration.pth`.

**c) Export the quantized weights**

```bash
python generate_weights.py --checkpoint results/kws/<run_id>/best_model_calibration.pth
```

This writes the `.mem` weight files to `HW/mem/`, which Vivado loads during synthesis.

---

### 3.2. Hardware: deploy on the FPGA

> **Goal:** synthesize the bitstream, program the XEM7310-A200, and run inference from the host PC.
>
> For board-specific setup (drivers, FrontPanel SDK, udev rules), see the dedicated guide: [XEM7310-A200 FPGA Setup](https://github.com/Neuro-inspired-Perception-and-Cognition/XEM7310-A200-FPGA-setup). Below is an overview of the main components used with the FPGA.

<img width="1489" height="551" alt="FrontPanel and Vivado overview" src="https://github.com/user-attachments/assets/77b1b41f-7028-4d0b-8498-7337e8a90394" />

**a) Install the host-side tooling**

```bash
pip install pyokaertool
```

**b) Open Vivado**

```bash
/xilinx/Vivado/2022.2/bin/vivado
```

**c) Create a new Vivado project**

Set the target part to `xc7a200tfbg484-1` and add the following sources (uncheck *Copy sources into project* for all repo files):

| Source type | Location |
|---|---|
| Design sources (`.sv`, `.v`) | `HW/src/`, `HW/src/GCNN/`, `HW/src/board_wrapper_files/` |
| Design sources (`.vhd`) | `HW/src/NAS/` |
| FrontPanel HDL (`.v`) | From your FrontPanel SDK installation |
| IP files (`.xci`) | `HW/ip/` — **exclude** `clk_wiz_zcu.xci` |
| Constraints (`.xdc`) | `HW/const/ok_constr.xdc` |

**d) Configure the design**

1. Set `ok_top_wrapper` as the **top module**.
2. In the IP Catalog, create the `clk_wiz_ok` IP (Clocking Wizard): 200 MHz differential input → `clk_out1` at 48 MHz, `clk_out2` at 200 MHz.
3. Run **Upgrade All IPs** to retarget any locked IPs to the Artix-7.

**e) Synthesize, implement, and generate the bitstream**

---

## 4. Running the system

The `data/` folder contains [NUMBER] `.npy` files with synthetic scenes. Choose the one you want to visualize, use your own, or use live events from the camera.

Then pick the script that matches your setup:

```bash
# Saliency map only (no modulation, uses .npy files)
python get_only_saliency.py

# Modulation with synthetic data: type commands in the terminal
python kws_mod_live_words.py

# Modulation with the camera: live camera + written commands
python kws_mod_cam_words.py

# Full system: live camera + spoken commands recognized on the FPGA
python kws_mod_cam_fpga.py
```

---

## Data

The [data folder](https://drive.google.com/drive/folders/1GRZ5qoTanfBDgTEOaytFajXEMWmhOAzg) contains the event recordings used in the paper and the SpeechEnergy dataset.

## Team

| Name | Affiliation | Role | Email |
| --- | --- | --- | --- |
| Rayane Rocha | NPC Lab, UFPB | Bachelor's student | rrrds@academico.ufpb.br |
| Paolo Ritirato | NPC Lab, FEL, CTU | Collaborator | paolo.ritirato@fel.cvut.cz |
| Piotr Wzorek | EPAS group, AGH University, Kraków | Collaborator | pwzorek@agh.edu.pl |
| Tomasz Kryjak | EPAS group, AGH University, Kraków | Collaborator | tomasz.kryjak@agh.edu.pl |
| Dr. Karla Štěpánová | Robotic Perception group, CIIRC, CTU | Co-supervisor | karla.stepanova@cvut.cz |
| Dr. Giulia D'Angelo | NPC Lab, FEL, CTU | Supervisor | giulia.dangelo@fel.cvut.cz |

## Acknowledgements

This work was carried out at the Neuro-inspired Perception and Cognition (NPC) Lab at FEL and the Robotic Perception group at CIIRC, Czech Technical University in Prague.

RR was supported by the [ROBOPROX Women's Forum](https://roboprox.eu/news/new-awardees-of-the-roboprox-women-forum-grants/) fellowship (EU, CZ.02.01.01/00/22_008/0004590), GDA and PR by the GAČR project PIONEER (26-23432S), and PW by the AGH [Excellence initiative — research university](https://excellence.agh.edu.pl/) programme and the Polish National Science Centre (2024/53/N/ST6/04331). This work used the PLGrid infrastructure (ACK Cyfronet AGH, grant PLG/2026/019156).

[^1]: G. D'Angelo, V. Clerico, C. Bartolozzi, M. Hoffmann, P. M. Furlong, A. Hadjiivanov, "Wandering around: A bioinspired approach to visual attention through object motion sensitivity," IEEE ICDL, 2025. [arXiv:2502.06747](https://arxiv.org/abs/2502.06747)
[^2]: A. Jiménez-Fernández et al., "A binaural neuromorphic auditory sensor for FPGA: A spike signal processing approach," IEEE Transactions on Neural Networks and Learning Systems, 2017. [PubMed](https://pubmed.ncbi.nlm.nih.gov/27479979/)
[^3]: K. Jeziorek et al., "Hardware-accelerated graph neural networks: an alternative approach for neuromorphic event-based audio classification and keyword spotting on SoC FPGA," 2026. [arXiv:2602.16442](https://arxiv.org/abs/2602.16442)
[^4]: W. Matykiewicz et al., "End-to-end keyword spotting on FPGA using graph neural networks with a neuromorphic auditory sensor," 2026. [arXiv:2605.09570](https://arxiv.org/abs/2605.09570)
[^5]: B. Hommel, J. Pratt, L. Colzato, R. Godijn, "Symbolic control of visual attention," Psychological Science, 2001. [doi:10.1111/1467-9280.00387](https://doi.org/10.1111/1467-9280.00387)
[^6]: J. Stoll, M. Thrun, A. Nuthmann, W. Einhäuser, "Overt attention in natural scenes: Objects dominate features," Vision Research, 2015. [CORE](https://core.ac.uk/display/82732384)
