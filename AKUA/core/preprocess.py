import os

def run_acolite():
    acolite_path = "acolite/acolite.exe"
    settings = "acolite/settings.txt"

    cmd = f"{acolite_path} --cli --settings={settings}"
    os.system(cmd)