@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo Instalando librerias y ejecutando el taller. Espera...
call :main > resultados.txt 2>&1
echo.
echo Listo. Revisa resultados.txt
pause
exit /b

:main
echo ===== Inicio %date% %time%
where py >nul 2>&1 && (set "PY=py -3") || (set "PY=python")
%PY% --version
if not exist venv\Scripts\python.exe (
  echo ===== Creando entorno virtual
  %PY% -m venv venv || (echo ERROR_VENV & exit /b 1)
)
echo ===== Instalando librerias
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install pandas scikit-learn matplotlib || (echo ERROR_PIP & exit /b 1)
set MPLBACKEND=Agg
for %%F in (ejercicio1_entregas.py ejercicio2_mantenimiento.py ejercicio3_temperatura.py ejercicio4_bateria.py) do (
  echo.
  echo ############################################################
  echo ##### %%F
  echo ############################################################
  venv\Scripts\python %%F
)
echo.
echo ===== FIN %date% %time%
exit /b
