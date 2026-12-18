#ifndef PLOTTER_APP_H
#define PLOTTER_APP_H

#include <stdbool.h>

/* Call after GPIO, USART1 and USART2 are initialized. */
bool PlotterApp_Init(void);
/* Call regularly in the main loop without blocking delays. */
void PlotterApp_Poll(void);

#endif
