+++
title = "Running Linux on a 2015 MacBook Pro"
description = "Set-up notes"
date = "2026-12-26"


[taxonomies]
tags=["linux"]


+++

I hope this journal will help many others repurpose their old 2015 MacBook Pros, hopefully with a 
little less struggle ! I did the same for a mid-2017 model, 
[check it out here](@/blog/zombiebook2018_bringup.md).

The laptop is a "Mid-2015 15-inch Macbook pro "Core i7" 2.2GHz". 
These are the steps I took to install Linux on it. I decided to go with **Ubuntu 24.04.5 LTS**.


> You can now find this in the "product name" in the following file after installing Linux: 
> `/sys/devices/virtual/dmi/id/product_name`.

## Keeping the original boot partition

macOS's original EFI boot partition (mounted on `/boot/efi`) is kept, since it contains the 
`APPLE` folder, which contains the firmware needed to make the camera and touchbar work. 
(supposedly)

MacOS can be reinstalled using Opt+Cmd+R on boot to go into Mac's recovery mode.

## Installing

Put *Ubuntu 24.04.5 LTS* on a USB using balenaEtcher.

Booted live session from USB by holding Option during boot.

In grub menu, pressed `e` while selecting `try/install ubuntu` to edit the command. After 
`quiet spash`, I added `intel_iommu=off`, because otherwise I had issues with the SSD.
I am very unsure about this, but if it works it works ! 

No internet connection chosen.

Manual partitionning :
- `nvme0n1p1` : MacOS original boot partition: leave unformatted.
Clear all other NVME partitions. Add the following new partitions:
- `nvme0n1p2` : `ext4` filesystem, mounted on `/`, 100GB
- `nvme0n1p3` : `ext4` filesystem, mounted on `/home`, all the remaining space
- `nvme0n1p4` : Swap, 16GB, same as RAM as rule of thumb

The `nvme0n` device is used for the bootloader: mounts `nvme0n1p1` on `/boot/efi`.

3rd party and media tool installed. I needed an Ethernet connection to get that.

Finish filling out installer information.

Boot into Ubuntu. The `intel_iommu=off` option is still necessary, but not added yet, so 
modify `/etc/default/grub`: Change 
```sh
GRUB_TIMEOUT_STYLE=menu # enables the grub menu
GRUB_TIMEOUT=10 # gives it a 10s timeout
GRUB_CMDLINE_LINUX_DEFAULT="quiet splash intel_iommu=off" # should already exist: disable intel_iommu
```

Run `sudo update-grub` for these to take effect.

Reboot. Update the system: 

```sh
sudo apt update
sudo apt upgrade
```

If upgrade fails, check `sudo dmesg` for errors about DMA and ATA1. It could mean `intel_iommu=on`.

## Tests

The following worked out of the box:
- Wifi
- Speaker
- USBs

The following didn't work out of the box:
- Webcam

## Webcam

The webcam drivers can be found in the FacetimeHD project on GitHub.

A gist with a script to build and install 

A script to do all of this that (almost) works out the box can be found here: 
`https://gist.github.com/ukn/a2f85e3420ae7d0f64db2274a9bc106b`. I needed 
`sudo apt install git make curl build-essential` before, and I had to run 
`sudo modprobe facetimehd` myself afterward. 

I also added a config option to `uvcvideo` :
`echo "options uvcvideo quirks=0x100" | sudo tee /etc/modprobe.d/uvcvideo.conf`

Reboot required after that.

To test:
```sh
sudo apt install cheese
cheese
```

Feel free to reach out for questions or comments !
