"""Locations of the data, the Opal Kelly environment and the KWS bitstream used by the paper experiments.

Every path can be overridden by an environment variable; by default everything lives inside the repository:

    VA_DATA_ROOT   paper_data/                      folder with the data downloaded from the paper's Google Drive
    VA_DAVIS_DIR   <VA_DATA_ROOT>/Event and Grayscale data - DAVIS/raw/events   DAVIS346 recordings of the monitor
    VA_RWO_DIR     <VA_DATA_ROOT>/Real World Objects/raw/events                 DAVIS346 recordings of real objects
    VA_GSCD_AUDIO  <VA_DATA_ROOT>/gsc_v2            Google Speech Commands v2 (.wav, one folder per word)
    VA_GSCD_TEST   <VA_GSCD_AUDIO>/testing_list.txt the GSCD v2 test split
    VA_OK_PYTHON   ok-venv/bin/python               python of the Opal Kelly environment (ok, sounddevice)
    KWS_BITFILE    bitstreams/kws_voicenas_5cls.bit NAS + KWS-GNN bitstream (5 classes) for the XEM7310-A200
"""
import os

REPO = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("VA_DATA_ROOT", os.path.join(REPO, "paper_data"))
DAVIS_EVENTS = os.environ.get("VA_DAVIS_DIR",
                              os.path.join(DATA_ROOT, "Event and Grayscale data - DAVIS", "raw", "events"))
DAVIS_RAW = os.path.dirname(DAVIS_EVENTS)          # events/ and the APS videos used for the ground truth
RWO_EVENTS = os.environ.get("VA_RWO_DIR", os.path.join(DATA_ROOT, "Real World Objects", "raw", "events"))
GSCD_AUDIO = os.environ.get("VA_GSCD_AUDIO", os.path.join(DATA_ROOT, "gsc_v2"))
GSCD_TEST = os.environ.get("VA_GSCD_TEST", os.path.join(GSCD_AUDIO, "testing_list.txt"))
OK_PYTHON = os.environ.get("VA_OK_PYTHON", os.path.join(REPO, "ok-venv", "bin", "python"))
KWS_BITFILE = os.environ.get("KWS_BITFILE", os.path.join(REPO, "bitstreams", "kws_voicenas_5cls.bit"))
