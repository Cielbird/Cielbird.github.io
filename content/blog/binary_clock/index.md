+++
title = "Lessons from my first PCB project"
date = "2026-12-27"

[taxonomies]
tags=["electronics", "embedded"]
+++

I recently made a PCB for an LED clock with an STM microcontroller. I didn't use any modules or 
dev-boards. These are some of the lessons I've learned:

1) Don't mess around when hand soldering small components
2) Don't mess around when choosing a crystal for an oscillator
3) LLMs can help, but nothing beats your own brains and guts when it comes to hardware.


{{ <image path="blog/binary_clock/clock.png" width={640} caption="The ''binary clock'' " /> }}

You might be wondering how this is a clock. Each row in the LED matrix corresponds to the seconds, 
minutes, hours, and week-day, respectively. The number for each row is displayed in binary.

Some features of this gadget :
- A fun tactile dial/button for adjusting the time
- A coin battery for keeping the time when the clock is unplugged
- A low-speed external crystal for accurate timekeeping
- Colorful lights

# Teeny-tiny components

The STM32G030F6P6 (what a mouthful!) is on the smaller side of the STM32s. 
For example, the $V_{BAT}$ and $V_{CC}$ pins are shared, which isn't the case for most STM32s. This small
form factor made the soldering of the MCU a hard task. My first power-on was a failure. I had 
trouble programming the chip, and turning the dial was making the LED flash, which was not normal 
at all. Turns I had taken a picture of exactly what had gone wrong.

{{ <image path="blog/binary_clock/clock_pins.jpg" caption="Bad pin alignment the STM32"/> }}

See those STM32 pins ? They're not quite aligned with the soldering pads, and I suspect that 
even just a speck of dust would be enough to short two of them. I used a heat-gun to re-solder 
the chip, and that fixed all my issues. 

# The magic crystal

To get the accurate 1Hz signal for my clock, you typically use a 32kHz crystal and the LSE 
oscillator. The 32.768kHz crystals are easy to find online. What you're 
*supposed* to do, as far as I'm aware, is

1) Chose a crystal with the right transconductance.

Then,

2) Chose the right capacitors to go with it.

I found [this guide](https://community.st.com/stm32-mcus-60/how-to-select-a-compatible-crystal-and-load-capacitors-for-stm32-with-layout-guidelines-148169) 
that is very informative for making these decisions.

Then, when hook it up to your STM and set up the code correctly, you'll have an oscillator that 
you can use for things like the real-time clock (RTC). 

I made the mistake of skipping step 1, and choosing the cheapest crystal I found...

I only discovered my mistakes when I tried to start the RTC using the LSE oscillator. The RTC 
set-up timed out, and my main program never ran past the set-up functions. 

So, last minute, I ordered another crystal with slightly different specs, and soldered it in. 
It worked !

I also calibrated the oscillator following [this guide](https://community.st.com/stm32-mcus-60/how-to-calibrate-the-stm32-s-real-time-clock-rtc-143098).

# Use of AI

I found that AI was somewhat helpful, but more often a distraction. I found that the answers to my 
issues were faster to find by following my gut feeling and by learning what I needed to learn. 

When I had my oscillator issue, AI gave me a huge variety of issues it could be. I spent my time 
explaining to the AI why the issue wasn't what it was proposing. I knew it was the crystal, thanks
to my confidence, my experience, and my gut feeling. So for finding the issue, AI was putting 
sticks in my wheels.

However, once the issue was found, AI was able to find the right crystal to use in place of the 
one I had. After the fact, I still spent some time learning about Pierce oscillators to know 
what I should have done in the first place. 

Also, because I enjoy coding, I didn't use AI to code. It was all bare-metal, and that's the most 
fun way to write in C for me.

The conclusion to all of this is that, although AI is cool, I'd much rather have the knowledge I 
need in my own brain and be able to use my own gut feeling. Especially with hardware projects, 
where my main tools are my eyes and hands.

{{ <image path="blog/binary_clock/clock_microscope.jpg" caption="Re-soldering the digital clock's crystal"/> }}

