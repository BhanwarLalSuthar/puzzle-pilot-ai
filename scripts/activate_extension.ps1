param([int]$Browser, [switch]$Resize)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class PilotClick {
[DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
[DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hwnd, int msg,int a,int b);
}
"@
[void][PilotClick]::SetProcessDPIAware()
$auto=[Windows.Automation.AutomationElement]
$tree=[Windows.Automation.TreeScope]
$hwnd=(Get-Process -Id $Browser).MainWindowHandle
$win=$auto::FromHandle($hwnd)
if ($Resize) {
    $button=$win.FindFirst($tree::Descendants,[Windows.Automation.PropertyCondition]::new(
        $auto::NameProperty, 'Side Panel Resize Handle (draggable)'))
} else {
    $buttons=$win.FindAll($tree::Descendants,[Windows.Automation.PropertyCondition]::new(
        $auto::ControlTypeProperty,[Windows.Automation.ControlType]::Button))
    $button=$buttons | Where-Object { $_.Current.Name -like 'Open PuzzlePilot*' } |
        Select-Object -First 1
}
if (!$button) {throw 'Expected Chrome control not found'}
$rect=$button.Current.BoundingRectangle
$bounds=$win.Current.BoundingRectangle
$x=[int]($rect.Left+$rect.Width/2-$bounds.Left)
$y=[int]($rect.Top+$rect.Height/2-$bounds.Top)
if ($Resize) {
    $x = [int]($rect.Left + 5 - $bounds.Left)
}
$point=($y -shl 16)+$x
# Test process only. Use client-area messages without moving the desktop cursor.
[void][PilotClick]::PostMessage($hwnd,512,0,$point)
Start-Sleep -Milliseconds 60
[void][PilotClick]::PostMessage($hwnd,513,1,$point)
if ($Resize) {
    foreach ($offset in 1..8) {
        Start-Sleep -Milliseconds 35
        [void][PilotClick]::PostMessage($hwnd,512,1,($point - 10*$offset))
    }
    $point -= 80
}
[void][PilotClick]::PostMessage($hwnd,514,0,$point)
if ($Resize) {
    Start-Sleep -Milliseconds 250
    $button.SetFocus()
    foreach ($i in 1..3) {
        [void][PilotClick]::PostMessage($hwnd,256,37,1)
        [void][PilotClick]::PostMessage($hwnd,257,37,1)
    }
}
