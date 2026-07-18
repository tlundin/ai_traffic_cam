# Proxmox VE API helper.
# Usage: .\pve.ps1 GET /nodes
#        .\pve.ps1 POST /nodes/overlord/qemu @{ vmid = 100; ... }
# Requires env vars PVEHOST, PVETICKET, PVECSRF (see scripts/pve-login.ps1).
param(
    [Parameter(Mandatory = $true)][string]$Method,
    [Parameter(Mandatory = $true)][string]$Path,
    [hashtable]$Params
)

$pveHost = if ($env:PVEHOST) { $env:PVEHOST } else { "192.168.1.139" }
$curlArgs = @('-sk', '-X', $Method, '-b', "PVEAuthCookie=$env:PVETICKET", '-H', "CSRFPreventionToken: $env:PVECSRF")
if ($Params) {
    foreach ($p in $Params.GetEnumerator()) {
        $curlArgs += @('--data-urlencode', "$($p.Key)=$($p.Value)")
    }
}
curl.exe @curlArgs "https://${pveHost}:8006/api2/json$Path"
