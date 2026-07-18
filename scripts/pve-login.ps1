# Authenticate to the Proxmox VE API and store the ticket in env vars for pve.ps1.
# Usage: .\pve-login.ps1 -Username root@pam
# Prompts for the password (or set PVEPASS env var beforehand).
param(
    [string]$Username = "root@pam",
    [string]$PveHost = "192.168.1.139"
)

$password = if ($env:PVEPASS) { $env:PVEPASS } else {
    (Get-Credential -UserName $Username -Message "Proxmox password").GetNetworkCredential().Password
}

$resp = curl.exe -sk --data-urlencode "username=$Username" --data-urlencode "password=$password" "https://${PveHost}:8006/api2/json/access/ticket" | ConvertFrom-Json
if (-not $resp.data.ticket) {
    Write-Error "Proxmox login failed"
    exit 1
}
$env:PVEHOST = $PveHost
$env:PVETICKET = $resp.data.ticket
$env:PVECSRF = $resp.data.CSRFPreventionToken
Write-Host "Logged in as $Username on $PveHost"
