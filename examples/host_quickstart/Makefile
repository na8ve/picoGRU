CC      ?= cc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Werror -I../../include
TARGET  := pico_run

all: $(TARGET)

$(TARGET): main.c ../../include/picogru_mcu.h
	$(CC) $(CFLAGS) main.c -o $(TARGET)

run: $(TARGET)
	./$(TARGET) lm     ../../models/pico-byte-lm-6k.mgru "CMD:TEMP>" 24
	./$(TARGET) intent ../../models/pico-intent-9k.mgru  "what does the iomux look like?"
	./$(TARGET) sensor ../../models/pico-sensor-4k.mgru

clean:
	rm -f $(TARGET) $(TARGET).exe
