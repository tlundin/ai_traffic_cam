# Deploy the app to the yolo VM (192.168.1.240) and (re)start the service.
# Usage: .\deploy\deploy.ps1   (from the repo root)
$ErrorActionPreference = "Stop"
$vm = "terje@192.168.1.240"
$sshOpts = @('-o', 'UserKnownHostsFile=NUL', '-o', 'StrictHostKeyChecking=accept-new', '-i', "$HOME\.ssh\id_ed25519")

ssh @sshOpts $vm "sudo mkdir -p /opt/yolo && sudo chown terje:terje /opt/yolo"
scp @sshOpts -r app config.yaml calibration.json requirements.txt deploy "${vm}:/opt/yolo/"
ssh @sshOpts $vm @'
set -e
cd /opt/yolo
find app deploy config.yaml calibration.json requirements.txt -type f -print0 | xargs -0 sed -i 's/\r$//'
if [ ! -d venv ]; then python3 -m venv venv; fi
./venv/bin/pip install -q -r requirements.txt
sudo cp deploy/yolo-stream.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable yolo-stream.service
sudo systemctl restart yolo-stream.service
'@
Write-Host "Deployed. Stream at http://192.168.1.240:8000/"
