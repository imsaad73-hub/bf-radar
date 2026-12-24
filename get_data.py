"""Downloads the public datasets into data/ and checks their SHA-256. The data are not redistributed with this repository."""
import hashlib, os, urllib.request
B = "https://raw.githubusercontent.com/"; U = B + "Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/"
FILES = {
    "CICIDS2017_sample.csv": (B + "Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/data/CICIDS2017_sample.csv", "03ba3626a0f9bb73b90c56772893e68b0577285130891cd7d811542c17b032dd"),
    "UNSW_NB15_training-set.csv": (U + "UNSW_NB15_training-set.csv", "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"),
    "UNSW_NB15_testing-set.csv": (U + "UNSW_NB15_testing-set.csv", "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559")}
if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for name, (url, want) in FILES.items():
        path = os.path.join("data", name)
        if not os.path.exists(path): print("downloading", name); urllib.request.urlretrieve(url, path)
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if got != want: raise SystemExit(f"{name}: checksum differs from the file used in the paper ({got})")
        print(name, "ok")
