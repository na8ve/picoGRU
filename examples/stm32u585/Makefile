# STM32U585 (Arm Cortex-M33 @ 160 MHz)
ARM_CC ?= arm-none-eabi-gcc
CFLAGS ?= -std=c99 -Os -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Wall -Wextra -Werror -I../../include

obj: main.c ../../include/picogru_mcu.h
	$(ARM_CC) $(CFLAGS) -c main.c -o stm32u585_picogru.o

host-syntax: main.c ../../include/picogru_mcu.h
	cc -std=c99 -Os -Wall -Wextra -Werror -I../../include -c main.c -o stm32u585_host.o
	rm -f stm32u585_host.o
