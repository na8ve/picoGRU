# TI LP-MSPM0C1104 (Arm Cortex-M0+, 16 KB Flash / 1 KB SRAM)
ARM_CC ?= arm-none-eabi-gcc
CFLAGS ?= -std=c99 -Os -mcpu=cortex-m0plus -mthumb -Wall -Wextra -Werror -I../../include

obj: main.c ../../include/picogru_mcu.h
	$(ARM_CC) $(CFLAGS) -c main.c -o mspm0c1104_picogru.o

host-syntax: main.c ../../include/picogru_mcu.h
	cc -std=c99 -Os -Wall -Wextra -Werror -I../../include -c main.c -o mspm0c1104_host.o
	rm -f mspm0c1104_host.o
