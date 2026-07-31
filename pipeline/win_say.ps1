param([Parameter(Mandatory=$true)][string]$Text)

# Speak $Text through the installed Windows SAPI voice. Local, offline, free -
# the Windows equivalent of macOS `say`, for TTS_BACKEND=system.
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer

# Pick a voice matching the text's language so Spanish turns don't get read by
# an English voice. Falls back to the system default when none is installed.
$spanish = $Text -match '[áéíóúñ¿¡]'
if ($spanish) {
    $es = $synth.GetInstalledVoices() |
        Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'es*' } |
        Select-Object -First 1
    if ($es) { $synth.SelectVoice($es.VoiceInfo.Name) }
}

$synth.Speak($Text)
$synth.Dispose()
