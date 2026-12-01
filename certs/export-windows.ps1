<#
.SYNOPSIS
    Save the certificates your network uses to re-sign HTTPS, so the Docker containers trust them.

.DESCRIPTION
    Opens a TLS connection to api.openai.com from Windows, lets Windows build the certificate
    chain with its own trust store, and writes every certificate of that chain except the
    server's own (the intermediates and the root) to certs\network-ca.crt in PEM format.
    On a network that intercepts HTTPS, that root is the proxy's or antivirus's certificate.

    Run from the repository root:
        powershell -ExecutionPolicy Bypass -File certs\export-windows.ps1
    then:
        docker compose up -d

.PARAMETER HostName
    Server to inspect (default api.openai.com).

.PARAMETER OutFile
    Where to write the PEM file (default certs\network-ca.crt next to this script).
#>
param(
    [string]$HostName = "api.openai.com",
    [string]$OutFile = (Join-Path $PSScriptRoot "network-ca.crt")
)

$tcp = [System.Net.Sockets.TcpClient]::new($HostName, 443)
try {
    $tls = [System.Net.Security.SslStream]::new($tcp.GetStream())
    $tls.AuthenticateAsClient($HostName)          # fails only if Windows itself distrusts the chain
    $leaf = [System.Security.Cryptography.X509Certificates.X509Certificate2]::new($tls.RemoteCertificate)
}
finally {
    $tcp.Dispose()
}

$chain = [System.Security.Cryptography.X509Certificates.X509Chain]::new()
$null = $chain.Build($leaf)

Write-Host "Server certificate for ${HostName}:"
Write-Host "  issued by: $($leaf.Issuer)"
Write-Host "Chain as Windows sees it (saved: everything below the server certificate):"
$pem = foreach ($element in ($chain.ChainElements | Select-Object -Skip 1)) {
    $cert = $element.Certificate
    Write-Host "  - $($cert.Subject)"
    "# $($cert.Subject)"
    "-----BEGIN CERTIFICATE-----"
    [Convert]::ToBase64String($cert.RawData, [Base64FormattingOptions]::InsertLineBreaks)
    "-----END CERTIFICATE-----"
}
$pem | Set-Content -Path $OutFile -Encoding ascii
Write-Host "Wrote $OutFile"
Write-Host "If the names above are public authorities only (DigiCert, Google Trust Services, Let's Encrypt,"
Write-Host "GlobalSign, Sectigo...), Windows sees no interception: the problem is elsewhere (see certs\README.md)."
