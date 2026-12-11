@echo off
rem Build the Step 2 tools with LLVM clang against the MSVC SDK/STL.
rem mm_bench links the ggml import libs from the lab's llama.cpp build (tag b13083, same as the prebuilt DLLs)
rem and loads the CPU and Vulkan backends at runtime from igpu-lab\bin-vulkan.
setlocal
set "LAB=C:\Users\buzzv\igpu-lab"
set "HERE=%~dp0"
if not defined VULKAN_SDK set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
if not exist "%HERE%bin" mkdir "%HERE%bin"

clang -O2 -Wall "%HERE%vk_fence.c" -I"%VULKAN_SDK%\Include" "%VULKAN_SDK%\Lib\vulkan-1.lib" -o "%HERE%bin\vk_fence.exe" || exit /b 1

clang++ -O2 -std=c++17 -Wall "%HERE%mm_bench.cpp" -I"%LAB%\llama.cpp\ggml\include" ^
  "%LAB%\llama.cpp\build\ggml\src\ggml.lib" "%LAB%\llama.cpp\build\ggml\src\ggml-base.lib" -o "%HERE%bin\mm_bench.exe" || exit /b 1
clang++ -O2 -std=c++17 -Wall -D_CRT_SECURE_NO_WARNINGS "%HERE%hybrid_prefill.cpp" -I"%LAB%\llama.cpp\ggml\include" ^
  "%LAB%\llama.cpp\build\ggml\src\ggml.lib" "%LAB%\llama.cpp\build\ggml\src\ggml-base.lib" -o "%HERE%bin\hybrid_prefill.exe" || exit /b 1
clang++ -O2 -std=c++17 -Wall -D_CRT_SECURE_NO_WARNINGS "%HERE%mm_tune.cpp" -I"%LAB%\llama.cpp\ggml\include" ^
  "%LAB%\llama.cpp\build\ggml\src\ggml.lib" "%LAB%\llama.cpp\build\ggml\src\ggml-base.lib" -o "%HERE%bin\mm_tune.exe" || exit /b 1
clang++ -O2 -std=c++17 -Wall -D_CRT_SECURE_NO_WARNINGS "%HERE%fa_tune.cpp" -I"%LAB%\llama.cpp\ggml\include" ^
  "%LAB%\llama.cpp\build\ggml\src\ggml.lib" "%LAB%\llama.cpp\build\ggml\src\ggml-base.lib" -o "%HERE%bin\fa_tune.exe" || exit /b 1
rem the core DLLs must sit next to the exe; backends (CPU variants, Vulkan, libomp) load from bin-vulkan
copy /y "%LAB%\bin-vulkan\ggml.dll" "%HERE%bin\" >nul
copy /y "%LAB%\bin-vulkan\ggml-base.dll" "%HERE%bin\" >nul
echo BUILD OK
