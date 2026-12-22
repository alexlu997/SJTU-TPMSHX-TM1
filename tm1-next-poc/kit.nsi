Unicode true
Name "TM1 Next · 本机验证版"
OutFile "TM1-Next-M02-x64.exe"
RequestExecutionLevel user
SetCompressor /SOLID lzma
InstallDir "$EXEDIR\TM1-Next-M02"
ShowInstDetails show
Page directory
Page instfiles
LoadLanguageFile "${NSISDIR}\Contrib\Language files\SimpChinese.nlf"
DirText "仅供本机空气及上海空气–水算例验证，非正式发行版。请选一个新的可写文件夹。完成后双击该目录下的 TM1.exe。"
Section
  IfFileExists "$INSTDIR\*.*" 0 empty
    SetErrorLevel 2
    Abort "目录已存在。请使用一个新目录，避免覆盖已有文件。"
  empty:
  SetOutPath "$INSTDIR"
  File /r "stage-m02\*.*"
SectionEnd
